"""
fuzz-core driver: differential fuzzing of OLD (bc3bd5d) against one or two candidate snapshots.

    python driver.py run --env old=/v-old/bin/python --env b12m-native=/v-b12m/bin/python:SDIM_REQUIRE_NATIVE=1 \
        --env b12m-pure=/v-b12m/bin/python:SDIM_NO_NATIVE=1 --env b17-native=/v-b17/bin/python:SDIM_REQUIRE_NATIVE=1 \
        --env b17-pure=/v-b17/bin/python:SDIM_NO_NATIVE=1 --first 0 --cases 100000 --lanes 1 --out OUT [--minutes M]
    python driver.py smoke ...           # same, capped at 120 s of fuzzing and 165 s in all (shrinking stops at the deadline)
    python driver.py repro --out OUT ID  # print the reproducer of one finding
    python driver.py recheck --out OUT --tag T --env old=... --env b17-native=... --env b17-pure=...
                                         # re-run OUT/repro/*.py in each env; compare candidate modes with OLD
    python driver.py case SEED...        # print the generated case(s) as Python
    Add --threads to run, smoke or case to select only shared-Program cases. Mixed smoke runs
    include one every 20 cases. Regular seeds, including those used by xpickle, are unchanged.

Every case runs in every env (separate processes: one lane = one long-lived worker per env, fed the
same case sequence; 2 % of the cases restart the lane first, i.e. run in a fresh process).  The
OLD is the reference.  Candidate modes are also compared within each snapshot. A finding is the first
step whose record differs; its signature is
(env class, step label, differing field[, exception types]).  New signatures are shrunk
(delta debugging over steps, then smaller shot counts and q) in a separate lane and written as a
standalone reproducer (OUT/repro/SIG.py) with each env's output (OUT/repro/SIG.ENV.txt).  Cases
marked new_only (gen kind "newapi": bit_packed=, method=, Circuit.building, which OLD lacks) are
compared native-to-pure within each candidate snapshot; the other newapi cases compare bit_packed=True
with OLD's samples packed in stim's layout.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import inspect
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen  # noqa: E402
import interp  # noqa: E402

CASE_TIMEOUT = 90.0


def parse_env(text):
    name, rest = text.split("=", 1)
    python, _, extra = rest.partition(":")
    env = dict(kv.split("=", 1) for kv in extra.split(",") if kv)
    return name, python, env


class Worker:
    def __init__(self, name, python, extra, tmp):
        self.name, self.python, self.extra, self.tmp = name, python, extra, tmp
        self.proc = None
        self.q = None
        self.meta = None

    def start(self):
        env = dict(os.environ)
        for k in ("SDIM_NO_NATIVE", "SDIM_REQUIRE_NATIVE", "SDIM_NATIVE_ISA", "PYTHONPATH"):
            env.pop(k, None)
        env.update({"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1", "FZC_TMP": self.tmp, "TMPDIR": self.tmp})
        env.update(self.extra)
        self.proc = subprocess.Popen(["nice", "-n", "19", self.python, "-P", os.path.join(HERE, "interp.py"), "serve"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(os.path.join(self.tmp, f"{self.name}-{os.getpid()}-{id(self)}.err"), "ab"),
                                     cwd=self.tmp, env=env, text=True, bufsize=1)
        self.q = queue.Queue()
        proc, q = self.proc, self.q

        def reader():
            for line in proc.stdout:
                q.put(line)
            q.put(None)
        threading.Thread(target=reader, daemon=True).start()
        first = self.q.get(timeout=300)
        if first is None:
            raise RuntimeError(f"worker {self.name} died at start")
        self.meta = json.loads(first)["meta"]

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self.proc = None

    def send(self, case):
        if self.proc is None or self.proc.poll() is not None:
            self.start()
        self.proc.stdin.write(json.dumps(case) + "\n")
        self.proc.stdin.flush()

    def receive(self, deadline):
        try:
            line = self.q.get(timeout=max(0.1, deadline - time.time()))
        except queue.Empty:
            self.stop()
            return {"status": "timeout"}
        if line is None:
            rc = self.proc.wait()
            self.proc = None
            return {"status": "crash", "rc": rc}
        out = json.loads(line)
        out["status"] = "ok"
        return out


class Lane:
    def __init__(self, envs, tmp):
        self.workers = [Worker(n, p, e, tmp) for n, p, e in envs]

    def run(self, case, timeout=CASE_TIMEOUT, fresh=False):
        if fresh:
            for w in self.workers:
                w.stop()
        for w in self.workers:
            try:
                w.send(case)
            except (BrokenPipeError, OSError):
                w.stop()
                w.send(case)
        deadline = time.time() + timeout
        return {w.name: w.receive(deadline) for w in self.workers}

    def stop(self):
        for w in self.workers:
            w.stop()


# ------------------------------------------------------------------------------------------------
# Comparison


def _first_leaf_diff(a, b, path=()):
    if type(a) is not type(b):
        return path + ("type",)
    if isinstance(a, list):
        if a and a[0] == "nd" and b and b[0] == "nd" and len(a) == 6 and len(b) == 6:
            for i, part in ((1, "dtype"), (2, "shape"), (3, "data")):
                if a[i] != b[i]:
                    return path + ("nd." + part,)
            ma, mb = a[5], b[5]
            if ma[0] != mb[0]:
                return path + ("nd.strides",)
            names = ("writeable", "owndata", "c_contiguous", "f_contiguous", "aligned")
            for i, nm in enumerate(names):
                if ma[1][i] != mb[1][i]:
                    return path + ("nd.flag." + nm,)
            if ma[2] != mb[2]:
                return path + ("nd.class",)
            return None
        if len(a) != len(b):
            return path + ("len",)
        for i, (x, y) in enumerate(zip(a, b)):
            d = _first_leaf_diff(x, y, path + (i,))
            if d:
                return d
        return None
    return None if a == b else path + ("value",)


def diff_records(ra, rb):
    """First differing step: (index, field, detail) or None."""
    if ra.get("status") != "ok" or rb.get("status") != "ok":
        if ra.get("status") == rb.get("status"):
            return None
        return (-1, f"status:{ra.get('status')}->{rb.get('status')}", "")
    for i, (x, y) in enumerate(zip(ra["recs"], rb["recs"])):
        if x["r"] != y["r"]:
            if x["r"][0] != y["r"][0]:
                return (i, f"outcome:{x['r'][0]}->{y['r'][0]}", f"{x['r'][1] if x['r'][0] != 'ok' else ''}|{y['r'][1] if y['r'][0] != 'ok' else ''}")
            if x["r"][0] in ("raise", "raise-base"):
                if x["r"][1] != y["r"][1]:
                    return (i, "exc-type", f"{x['r'][1]}|{y['r'][1]}")
                return (i, "exc-msg", x["r"][1])
            if x["r"][0] == "harness":
                return (i, "harness", "")
            leaf = _first_leaf_diff(x["r"][1], y["r"][1])
            return (i, "value:" + (str(leaf[-1]) if leaf else "?"), "")
        for f in ("rng", "w", "out", "err"):
            if x.get(f) != y.get(f):
                return (i, {"w": "warnings", "out": "stdout", "err": "stderr"}.get(f, f), "")
    if len(ra["recs"]) != len(rb["recs"]):
        return (min(len(ra["recs"]), len(rb["recs"])), "nrecs", "")
    if ra.get("fdout") != rb.get("fdout"):
        return (len(ra["recs"]) - 1, "fdout", "")
    return None


def step_label(case, i):
    if i < 0 or i >= len(case["steps"]):
        return "case"
    src, label = interp.render(case["steps"][i])
    return label


def signature(case, d):
    i, field, detail = d
    label = step_label(case, i)
    label = re.sub(r"\d+", "#", label)
    if field.startswith("exc-msg"):
        return f"{label}|{field}|{detail}"
    return f"{label}|{field}|{detail}"


def sig_id(sig):
    return hashlib.sha1(sig.encode()).hexdigest()[:10]


# ------------------------------------------------------------------------------------------------
# Shrinking and reproducers


def interesting(lane, ref, other, case, want, timeout):
    res = lane.run(case, timeout=timeout)
    d = diff_records(res[ref], res[other])
    if d is None:
        return False, res
    return signature(case, d) == want, res


def ddmin_steps(test, steps, budget):
    """Classic ddmin over steps[1:] (the seed step stays)."""
    head, items = steps[:1], steps[1:]
    n = 2
    while len(items) >= 2 and budget[0] > 0:
        chunk = max(1, len(items) // n)
        reduced = False
        for start in range(0, len(items), chunk):
            cand = items[:start] + items[start + chunk:]
            budget[0] -= 1
            if budget[0] <= 0:
                break
            if test(head + cand):
                items = cand
                n = max(n - 1, 2)
                reduced = True
                break
        if not reduced:
            if chunk == 1:
                break
            n = min(len(items), n * 2)
    # single-step removal pass
    i = 0
    while i < len(items) and budget[0] > 0:
        cand = items[:i] + items[i + 1:]
        budget[0] -= 1
        if test(head + cand):
            items = cand
        else:
            i += 1
    return head + items


def simplify_values(test, steps, budget):
    steps = json.loads(json.dumps(steps))
    for i, s in enumerate(steps):
        if budget[0] <= 0:
            break
        if s[0] == "call" and s[4] and isinstance(s[4][0], int) and not isinstance(s[4][0], bool) and 2 < s[4][0] < 2 ** 62:
            for v in (1, 2, 5, s[4][0] // 2):
                if v >= s[4][0]:
                    continue
                cand = json.loads(json.dumps(steps))
                cand[i][4][0] = v
                budget[0] -= 1
                if test(cand):
                    steps = cand
                    break
        if s[0] == "call" and s[5]:
            for k in list(s[5]):
                cand = json.loads(json.dumps(steps))
                del cand[i][5][k]
                budget[0] -= 1
                if budget[0] > 0 and test(cand):
                    steps = cand
        if s[0] == "let" and s[2].startswith("Circuit("):
            m = re.match(r"Circuit\((\d+), (\d+)\)$", s[2])
            if m:
                for dd in (2, 3, 5):
                    if dd >= int(m.group(2)):
                        break
                    cand = json.loads(json.dumps(steps))
                    cand[i][2] = f"Circuit({m.group(1)}, {dd})"
                    budget[0] -= 1
                    if test(cand):
                        steps = cand
                        break
    return steps


def repro_script(case, envs_note=""):
    srcs = [interp.render(s)[0] for s in case["steps"]]
    canon_src = inspect.getsource(interp.canon) + "\n" + inspect.getsource(interp.Ctx) + "\n" + inspect.getsource(interp.rng_digest) + "\n" + inspect.getsource(interp._sha)
    lines = [
        "# fuzz-core reproducer (standalone).  Run it with each sdim install and compare the outputs:",
        "#   cd /tmp && PYTHONHASHSEED=0 python -P THIS.py            (and SDIM_NO_NATIVE=1 for the pure mode)",
        f"# case seed {case['seed']} kind {case['kind']}. {envs_note}",
        "import json, re, hashlib",
        interp.PRELUDE,
        "_ADDR = re.compile(r\" at 0x[0-9a-fA-F]+|0x[0-9a-f]{8,}\")",
        canon_src,
        "_ctx = Ctx()",
        "_ctx.prefixes.append((os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__))), '<site>'))",
        "STEPS = " + json.dumps(srcs, indent=1),
        "import warnings",
        "for _i, _src in enumerate(STEPS):",
        "    print(f'[{_i}] {_src}')",
        "    with warnings.catch_warnings(record=True) as _caught:",
        "        warnings.simplefilter('always')",
        "        try:",
        "            _buf = io.StringIO()",
        "            with contextlib.redirect_stdout(_buf):",
        "                exec(_src, globals())",
        "            _c = canon(_, _ctx)",
        "            _txt = json.dumps(_c)",
        "            print('    -> ok', _txt if len(_txt) < 400 else _txt[:400] + ' ... sha ' + _sha(_txt.encode()))",
        "        except Exception as _e:",
        "            print('    -> raise', type(_e).__module__ + '.' + type(_e).__qualname__ + ':', _ctx.mask(str(_e)))",
        "    if _buf.getvalue():",
        "        print('    stdout', repr(_ctx.mask(_buf.getvalue())[:300]))",
        "    for _w in _caught:",
        "        print('    warning', _w.category.__name__, _ctx.mask(str(_w.message))[:300])",
        "    print('    rng', rng_digest())",
    ]
    return "\n".join(lines) + "\n"


def run_repro(path, python, extra, tmp, timeout=300):
    env = dict(os.environ)
    for k in ("SDIM_NO_NATIVE", "SDIM_REQUIRE_NATIVE", "PYTHONPATH"):
        env.pop(k, None)
    env.update({"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    env.update(extra)
    try:
        p = subprocess.run(["nice", "-n", "19", python, "-P", path], cwd=tmp, env=env, capture_output=True, text=True, timeout=timeout)
        return p.stdout + (f"\n[stderr]\n{p.stderr[-3000:]}" if p.stderr.strip() else "") + f"\n[exit {p.returncode}]\n"
    except subprocess.TimeoutExpired:
        return "[timeout]\n"


# ------------------------------------------------------------------------------------------------
# Coverage


_CALL = re.compile(r"(?:\b([A-Za-z_][\w.]*)\.)?([A-Za-z_]\w*)\(")


class Coverage:
    def __init__(self):
        self.calls = collections.Counter()
        self.gates = collections.Counter()
        self.kwargs = collections.Counter()
        self.qs = collections.Counter()
        self.kinds = collections.Counter()
        self.sizes = collections.Counter()
        self.outcomes = collections.Counter()

    def add(self, case, ref_result):
        self.kinds[case["kind"]] += 1
        nops = 0
        for i, s in enumerate(case["steps"]):
            src, label = interp.render(s)
            for m in _CALL.finditer(src):
                self.calls[m.group(2)] += 1
            if s[0] == "call":
                if s[3] in ("add_gate", "add_gates") and s[4] and isinstance(s[4][0], str):
                    self.gates[s[4][0]] += 1
                    nops += 1
                    for k in s[5]:
                        self.kwargs[f"{s[4][0]}:{k}"] += 1
                else:
                    self.kwargs[f"{s[3]}:" + ",".join(sorted(s[5]))] += 1
            if s[0] == "let":
                m = re.match(r"(?:Circuit|ExtendedTableau|WeylTableau)\((\S+), (\S+?)[,)]", s[2])
                if m:
                    self.qs[m.group(2)] += 1
            if ref_result.get("status") == "ok" and i < len(ref_result["recs"]):
                self.outcomes[(label.split(" ")[-1][:40], ref_result["recs"][i]["r"][0])] += 1
        b = "0" if nops == 0 else "1-14" if nops < 15 else "15-45" if nops < 46 else "46-160" if nops < 161 else "161+"
        self.sizes[b] += 1

    def dump(self):
        return {"kinds": dict(self.kinds), "qs": dict(self.qs.most_common()), "sizes": dict(self.sizes),
                "gates": dict(self.gates.most_common()), "calls": dict(self.calls.most_common()),
                "kwargs": dict(self.kwargs.most_common(400)),
                "outcomes": {f"{a}:{b}": c for (a, b), c in self.outcomes.most_common(400)}}


# ------------------------------------------------------------------------------------------------
# Main loop


class Fuzzer:
    def __init__(self, args):
        self.args = args
        self.envs = [parse_env(e) for e in args.env]
        names = {env[0] for env in self.envs}
        if self.envs[0][0] != "old" or len(self.envs) not in (3, 5) or len(names) != len(self.envs):
            raise ValueError("use old + one or two <tag>-native/<tag>-pure pairs")
        self.pairs = {}
        for name in names:
            if name.endswith("-native"):
                tag = name[:-7]
                pure = f"{tag}-pure"
                if pure not in names:
                    raise ValueError(f"{name} has no matching {pure}")
                self.pairs[tag] = (name, pure)
        if len(self.pairs) != (len(self.envs) - 1) // 2:
            raise ValueError("candidate environments must be complete -native/-pure pairs")
        self.ref = self.envs[0][0]
        self.coverage_env = next(env[0] for env in reversed(self.envs) if env[0].endswith("-native"))
        self.out = os.path.abspath(args.out)
        os.makedirs(os.path.join(self.out, "repro"), exist_ok=True)
        os.makedirs(os.path.join(self.out, "cases"), exist_ok=True)
        self.tmp = os.path.join(self.out, "tmp")
        os.makedirs(self.tmp, exist_ok=True)
        import faulthandler
        import signal
        self._stacks = open(os.path.join(self.out, "stacks.txt"), "a")
        faulthandler.register(signal.SIGUSR1, file=self._stacks, all_threads=True)
        self.lock = threading.RLock()
        self.cov = Coverage()
        self.findings = {}  # sig -> info
        self.counts = collections.Counter()
        self.shrink_q = queue.Queue()
        self.stop_at = time.time() + args.minutes * 60 if args.minutes else None
        self.log = open(os.path.join(self.out, "progress.log"), "a")
        self.caselog = open(os.path.join(self.out, "cases.log"), "a", buffering=1 << 16)
        self.done = 0
        self.metas = {}
        existing = os.path.join(self.out, "findings.jsonl")
        if os.path.exists(existing):
            for line in open(existing):
                row = json.loads(line)
                self.findings[row["sig"]] = row
                if row.get("status") == "new" and os.path.exists(os.path.join(self.out, "cases", f"{row['id']}.json")):
                    self.shrink_q.put(row["sig"])

    def note(self, msg):
        with self.lock:
            self.log.write(time.strftime("%H:%M:%S ") + msg + "\n")
            self.log.flush()

    def lane_loop(self, k, seeds):
        lane = Lane(self.envs, self.tmp)
        for seed in seeds:
            if self.stop_at and time.time() > self.stop_at:
                break
            try:
                shared = self.args.threads or (self.args.mode == "smoke" and (seed - self.args.first) % 20 == 0)
                case = gen.make_case(seed, "threads" if shared else None)
            except Exception as e:  # noqa: BLE001
                self.note(f"lane {k} seed {seed}: generator error {e!r}")
                continue
            try:
                res = lane.run(case, fresh=case["fresh"])
            except Exception as e:  # noqa: BLE001
                self.note(f"lane {k} seed {seed}: harness error {e!r}")
                lane.stop()
                continue
            for w in lane.workers:
                if w.meta and w.name not in self.metas:
                    self.metas[w.name] = w.meta
            self.handle(case, res)
        lane.stop()

    def handle(self, case, res):
        ref = res[self.ref]
        # new_only cases use API that OLD lacks (bit_packed=, method=, Circuit.building): native~pure only.
        new_only = bool(case.get("new_only"))
        with self.lock:
            self.done += 1
            self.cov.add(case, res[self.coverage_env] if new_only else ref)
            for name, r in res.items():
                self.counts[f"{name}:{r.get('status')}"] += 1
                if case["kind"] == "threads" and r["status"] == ref["status"] == "ok":
                    self.check_threads(case, name, r["recs"], ref["recs"])
            self.caselog.write(json.dumps([case["seed"], case["kind"], len(case["steps"]),
                                           {n: r.get("t", r.get("status")) for n, r in res.items()}]) + "\n")
        diffs = {}
        if new_only or ref.get("status") != "timeout":
            for name, _, _ in ([] if new_only else self.envs[1:]):
                d = diff_records(ref, res[name])
                if d:
                    if d[1] == "status:ok->timeout":
                        self.counts[f"{name}:pending_timeout"] += 1
                        continue
                    diffs[name] = d
        for native, pure in self.pairs.values():
            if res[native].get("status") == res[pure].get("status") == "ok":
                d = diff_records(res[native], res[pure])
                if d:
                    diffs[f"{native}~{pure}"] = d
        for mode in ("native", "pure"):
            versions = [name for name, _, _ in self.envs if name.endswith("-" + mode)]
            for older, newer in zip(versions, versions[1:]):
                if res[older].get("status") == res[newer].get("status") == "ok":
                    d = diff_records(res[older], res[newer])
                    if d:
                        diffs[f"{older}~{newer}"] = d
        if not diffs:
            return
        for name, d in diffs.items():
            sig = signature(case, d)
            cls = name
            with self.lock:
                self.counts["mismatch"] += 1
                f = self.findings.get(sig)
                if f is None:
                    f = {"sig": sig, "id": sig_id(sig), "envs": [], "count": 0, "first_seed": case["seed"], "kind": case["kind"],
                         "step": d[0], "field": d[1], "detail": d[2], "status": "new"}
                    self.findings[sig] = f
                    with open(os.path.join(self.out, "cases", f"{f['id']}.json"), "w") as fh:
                        json.dump({"case": case, "results": res}, fh)
                    self.shrink_q.put(sig)
                    self.note(f"NEW finding {f['id']} {sig} env={cls} seed={case['seed']}")
                f["count"] += 1
                if cls not in f["envs"]:
                    f["envs"].append(cls)
                    if f["status"] not in ("new",):
                        f.setdefault("late_envs", []).append(cls)

    def check_threads(self, case, name, recs, old):
        """Check each batch against its own serial run and compare serial controls with OLD."""
        for i, step in enumerate(case["steps"]):
            if step[0] != "call" or not isinstance(step[6], list) or step[6][0] != "threads":
                continue
            # k_threads emits serial calls, result multiset, state, reseed, batch, state.
            serial, state = recs[i - 3], recs[i - 2]
            old_serial, old_state = old[i - 3], old[i - 2]
            serial_rng, old_serial_rng = recs[i - 4], old[i - 4]
            self.counts[f"{name}:batches"] += 1
            self.counts[f"{name}:thread_calls"] += step[6][1]
            checks = {
                "control": (serial["r"][0] == state["r"][0] == old_serial["r"][0] == old_state["r"][0] == "ok"
                            and serial["r"] == old_serial["r"]
                            and state["r"] == old_state["r"]),
                "serial_rng": serial_rng["rng"] == old_serial_rng["rng"],
                "result": recs[i]["r"] == serial["r"],
                "rng": recs[i]["rng"] == serial_rng["rng"],
                "state": recs[i + 1]["r"] == state["r"],
            }
            for field, same in checks.items():
                if not same:
                    self.counts[f"{name}:serial_diff:{field}"] += 1
                    self.note(f"serial diff: {name} seed={case['seed']} step={i} {step[3]} field={field}")

    def shrink_loop(self):
        lane = None
        while True:
            try:
                sig = self.shrink_q.get(timeout=5)
            except queue.Empty:
                if self.finished:
                    break
                continue
            if sig is None:
                break
            f = self.findings[sig]
            if self.deadline and time.time() > self.deadline:
                f["status"] = "unshrunk (smoke deadline; case in cases/)"
                self.save_findings()
                continue
            try:
                if lane:
                    lane.stop()
                lane = Lane(self.envs, self.tmp)
                self.shrink_one(lane, f)
            except Exception as e:  # noqa: BLE001
                f["status"] = f"shrink-error {e!r}"
                self.note(f"shrink {f['id']} error {e!r}")
            self.save_findings()
        if lane:
            lane.stop()

    def shrink_one(self, lane, f):
        data = json.load(open(os.path.join(self.out, "cases", f"{f['id']}.json")))
        case = data["case"]
        env_names = [n for n, _, _ in self.envs]
        other = f["envs"][0]
        if "~" in other:
            ref, other = other.split("~")
        else:
            ref = self.ref
        # Reproduce in fresh processes first.
        lane.stop()
        ok, res = interesting(lane, ref, other, case, f["sig"], CASE_TIMEOUT * 2)
        if not ok:
            f["status"] = "not-reproduced-fresh"
            ok2, res = interesting(lane, ref, other, case, f["sig"], CASE_TIMEOUT * 2)
            if not ok2:
                self.note(f"shrink {f['id']}: not reproduced in fresh processes (history/flaky)")
                f["status"] = "not-reproduced"
                self.write_repro(f, case, lane, env_names)
                return
        budget = [self.args.shrink_budget]

        def test(steps):
            if self.deadline and time.time() > self.deadline:
                return False
            cand = dict(case, steps=steps)
            good, _ = interesting(lane, ref, other, cand, f["sig"], 60)
            return good

        steps = ddmin_steps(test, case["steps"], budget)
        steps = simplify_values(test, steps, budget)
        steps = ddmin_steps(test, steps, budget)
        small = dict(case, steps=steps)
        f["status"] = "shrunk"
        f["steps_before"] = len(case["steps"])
        f["steps_after"] = len(steps)
        self.write_repro(f, small, lane, env_names)
        self.note(f"shrunk {f['id']} {len(case['steps'])} -> {len(steps)} steps")

    def write_repro(self, f, case, lane, env_names):
        lane.stop()
        path = os.path.join(self.out, "repro", f"{f['id']}.py")
        with open(path, "w") as fh:
            fh.write(repro_script(case, f"signature: {f['sig']}"))
        with open(os.path.join(self.out, "repro", f"{f['id']}.case.json"), "w") as fh:
            json.dump(case, fh)
        outs = {}
        for name, python, extra in self.envs:
            outs[name] = run_repro(path, python, extra, self.tmp)
            with open(os.path.join(self.out, "repro", f"{f['id']}.{name}.txt"), "w") as fh:
                fh.write(outs[name])
        base = self.coverage_env if case.get("new_only") else self.ref
        f["repro_differs"] = {n: outs[n] != outs[base] for n in env_names[1:] if n != base}

    def save_findings(self):
        with self.lock:
            self.caselog.flush()
            rows = list(self.findings.values())
            with open(os.path.join(self.out, "findings.jsonl.tmp"), "w") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
            os.replace(os.path.join(self.out, "findings.jsonl.tmp"), os.path.join(self.out, "findings.jsonl"))
            with open(os.path.join(self.out, "coverage.json"), "w") as fh:
                json.dump({"done": self.done, "counts": dict(self.counts), "metas": self.metas, "coverage": self.cov.dump()}, fh, indent=1)

    def run(self):
        self.finished = False
        self.deadline = (time.time() + self.args.deadline) if self.args.deadline else 0
        L = self.args.lanes
        seeds = list(range(self.args.first, self.args.first + self.args.cases))
        threads = [threading.Thread(target=self.lane_loop, args=(k, seeds[k::L]), daemon=True) for k in range(L)]
        shr = threading.Thread(target=self.shrink_loop, daemon=True)
        t0 = time.time()
        for t in threads:
            t.start()
        shr.start()
        last = 0
        while any(t.is_alive() for t in threads):
            time.sleep(2)
            if time.time() - last > 30:
                last = time.time()
                self.save_findings()
                rate = self.done / max(1e-9, time.time() - t0)
                self.note(f"done {self.done} ({rate:.1f}/s) findings {len(self.findings)} counts {dict(self.counts)}")
        self.finished = True
        if self.args.no_wait_shrink:
            self.shrink_q.put(None)
        shr.join()
        self.save_findings()
        self.note(f"finished: {self.done} cases, {len(self.findings)} signatures, {time.time() - t0:.0f} s")
        print(f"cases {self.done}  signatures {len(self.findings)}  out {self.out}")
        if self.cov.kinds["threads"]:
            print("shared Program vs OLD serial:", {k: v for k, v in self.counts.items()
                                                    if "serial_diff" in k or k.endswith((":thread_calls", ":batches"))})
        for f in self.findings.values():
            print(f"  {f['id']} x{f['count']} {f['envs']} {f['status']} {f['sig']}")


def recheck(args):
    """Re-run every reproducer in OUT/repro (or the dirs/files given) in each --env and compare with OLD.

    With an env named "old" first, its fresh output is the reference (and a change from the stored
    OLD output is reported as old-changed); otherwise the stored ID.old.txt is.  --regen rewrites each
    ID.py from ID.case.json with the current harness first (new masks, new canon).
    """
    envs = [parse_env(e) for e in args.env]
    env_names = {name for name, _, _ in envs}
    pairs = {name: (name, name[:-7] + "-pure") for name, _, _ in envs
             if name.endswith("-native") and name[:-7] + "-pure" in env_names}
    version_pairs = [(a, b) for mode in ("native", "pure")
                     for a, b in zip([n for n, _, _ in envs if n.endswith("-" + mode)],
                                     [n for n, _, _ in envs if n.endswith("-" + mode)][1:])]
    tag = args.tag or "recheck"
    paths = []
    for x in (args.rest or [os.path.join(args.out, "repro")]):
        paths += sorted(os.path.join(x, f) for f in os.listdir(x) if f.endswith(".py")) if os.path.isdir(x) else [x]
    tmp = os.path.join(os.path.abspath(args.out), "tmp")
    os.makedirs(tmp, exist_ok=True)
    bad = 0
    for path in paths:
        stem = path[:-3]
        if args.regen and os.path.exists(stem + ".case.json"):
            head = [ln for ln in open(path) if ln.startswith("# case seed")]
            note = head[0].split(". ", 1)[1].strip() if head and ". " in head[0] else ""
            with open(path, "w") as fh:
                fh.write(repro_script(json.load(open(stem + ".case.json")), note))
        if os.path.exists(stem + ".case.json") and json.load(open(stem + ".case.json")).get("new_only"):
            # API that OLD lacks: compare native and pure for each candidate snapshot.
            outs = {}
            for name, python, extra in envs:
                outs[name] = run_repro(path, python, extra, tmp)
                with open(f"{stem}.{tag}-{name}.txt", "w") as fh:
                    fh.write(outs[name])
            row = ["new-only"]
            for native, pure in pairs.values():
                differs = outs[native] != outs[pure]
                bad += differs
                row.append(f"{native}~{pure}={'DIFFERS' if differs else 'same'}")
            for older, newer in version_pairs:
                differs = outs[older] != outs[newer]
                bad += differs
                row.append(f"{older}~{newer}={'DIFFERS' if differs else 'same'}")
            print(os.path.basename(stem), " ".join(row), flush=True)
            continue
        stored = open(stem + ".old.txt").read() if os.path.exists(stem + ".old.txt") and not args.regen else None
        ref, row, outs = stored, [], {}
        for k, (name, python, extra) in enumerate(envs):
            out = run_repro(path, python, extra, tmp)
            outs[name] = out
            with open(f"{stem}.{tag}-{name}.txt", "w") as fh:
                fh.write(out)
            if k == 0 and name == "old":
                if stored is not None and out != stored:
                    row.append("old-changed")
                ref = out
                if args.regen:
                    with open(stem + ".old.txt", "w") as fh:
                        fh.write(out)
                continue
            if ref is None:
                ref = out
                row.append(f"{name}=ref")
                continue
            same = out == ref
            bad += not same
            row.append(f"{name}={'same-as-old' if same else 'DIFFERS'}")
        for native, pure in pairs.values():
            differs = outs[native] != outs[pure]
            bad += differs
            row.append(f"{native}~{pure}={'DIFFERS' if differs else 'same'}")
        for older, newer in version_pairs:
            differs = outs[older] != outs[newer]
            bad += differs
            row.append(f"{older}~{newer}={'DIFFERS' if differs else 'same'}")
        print(os.path.basename(stem), " ".join(row), flush=True)
    print(f"{len(paths)} reproducers, {bad} comparison differences")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("run", "smoke", "repro", "case", "recheck"))
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--cases", type=int, default=1000)
    ap.add_argument("--lanes", type=int, choices=(1, 2), default=1)
    ap.add_argument("--threads", action="store_true", help="only shared-Program cases (no seed keyword)")
    ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--shrink-budget", type=int, default=150)
    ap.add_argument("--no-wait-shrink", action="store_true")
    ap.add_argument("--deadline", type=float, default=0, help="seconds; after it shrinking stops")
    ap.add_argument("--out", default="fuzz-out")
    ap.add_argument("--tag", default="")
    ap.add_argument("--regen", action="store_true", help="recheck: rewrite ID.py from ID.case.json first")
    ap.add_argument("rest", nargs="*")
    args = ap.parse_args()
    if args.mode == "case":
        for s in args.rest:
            c = gen.make_case(int(s), "threads" if args.threads else None)
            print(json.dumps(c))
            for src, label in interp.render_case(c):
                print("   ", src)
        return
    if args.mode == "repro":
        f = [json.loads(x) for x in open(os.path.join(args.out, "findings.jsonl")) if args.rest[0] in x][0]
        print(open(os.path.join(args.out, "repro", f["id"] + ".py")).read())
        return
    if args.mode == "recheck":
        recheck(args)
        return
    if args.mode == "smoke":
        args.minutes = min(args.minutes or 2.0, 2.0)
        args.shrink_budget = min(args.shrink_budget, 40)
        args.deadline = args.deadline or 165
    Fuzzer(args).run()


if __name__ == "__main__":
    main()
