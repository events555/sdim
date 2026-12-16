#!/usr/bin/env python3
"""Report of a matrix run (matrix.sh).  usage: mreport.py MDIR [REFCELL] > report.md

Per cell: the dependency versions, the results of every job class, the pytest counts by mode, and how
they differ from the reference cell (default py312-new). Every failing test and every non-zero job is
classified with the registry below as an expected result, a product bug, a test bug or an environment
problem; anything the registry does not match is listed as UNCLASSIFIED with the end of its log, and
needs a root cause by hand. Count differences from the reference are explained by the classified
failures and by skip reasons (pytest -rs) the registry knows; others are listed as UNEXPLAINED.
"""
import collections
import json
import os
import re
import sys
from pathlib import Path

M = Path(sys.argv[1])
REF = sys.argv[2] if len(sys.argv) > 2 else "py312-new"


PREWARMED = set((M / "PREWARM").read_text().split()) if (M / "PREWARM").exists() else set()


def ver(s):
    return tuple(int(x) for x in re.findall(r"\d+", s or "0")[:3])


# Known results. "test": regex on the failing test id (relative to the repository root); "job"/"rc": regex on
# the job and its exit code; "cond": condition on the cell's versions (dict of version tuples).
KNOWN = [
    dict(id="no-tests", cls="expected", job=r"^t:\w+:tests/test_dem_sampler\.py$", rc="5",
         text="tests/test_dem_sampler.py holds no tests, so pytest exits with 5"),
    dict(id="F1", cls="test bug", cond=lambda v: v["numpy"] < (2,),
         test=r"^shepherd/tests/test_pymatching_batch\.py::test_odd_cycle_is_the_shortest_cycle_of_nonzero_observables",
         text="NumPy 1.x: the reference helper XORs a Python int with np.uint64 (float64, no bitwise_xor); "
              "fixed on wp7-pyver 6de8522"),
    dict(id="F3", cls="product bug (numerics of the thread-count cost; samples unaffected)", cond=lambda v: v["numpy"] < (2, 3),
         test=r"^tests/test_native_first_call\.py::test_native_block_states_and_sum_match_numpy",
         text="NumPy < 2.3 sums float64 in 8192-item buffers, native numpy_sum is whole-array pairwise; "
              "fix on wp7-pyver 340e726"),
    dict(id="F2", cls="dependency version (numba < 0.59)", cond=lambda v: v.get("numba", (99,)) < (0, 59),
         test=r"^tests/test_jit_modes\.py::", log=r"TimeoutExpired: Command .* timed out after \d+ seconds",
         text="numba < 0.59 compiles sdim's inline='always' kernels about 10x slower (InlineInlinables deep-copies "
              "their IR), so the test's child process exceeds its timeout=600; floor numba>=0.59 on wp7-pyver d879351"),
    dict(id="F5", cls="test bug", cond=lambda v: v["numpy"] < (1, 24),
         test=r"^tests/test_native_first_call\.py::test_native_tableau_identity_copies_and_basis_check_match_numpy",
         text="NumPy 1.23: int64 * Python int >= 2**32 has dtype 'q', not 'l', so the native check declines; "
              "fixed on wp7-pyver e201e8a"),
    dict(id="T1", cls="flaky test (CPU-time ratio, thin margin on Python 3.14)", cond=lambda v: v["python"] >= (3, 14),
         test=r"^tests/test_dem_robustness\.py::test_bytecode_scan_is_a_small_part_of_the_symbolic_call$",
         text="asserts scan/total CPU time < 0.4; the ratio is 0.33-0.36 on 3.14 (0.24 on 3.12) whatever the "
              "dependencies, so a rare outlier fails it (b11 and b12m matrices: 1 failure each, both SDIM_NO_NATIVE=1; "
              "0 in ~600 + 12 reruns)"),
    dict(id="C", cls="test bug (timed outside the product's GC pause)", cond=lambda v: v["python"] < (3, 12),
         test=r"^tests/test_dem_backward\.py::test_compile_time_is_linear_in_rounds$", log=r"large / small < 9",
         text="timed _compile(c).mechanisms(True) with the cyclic collector running, which from_circuit pauses; on "
              "3.11 its collections add a step between 600 and 1200 rounds, ratio 7.4-11 vs bound 9; fixed on "
              "wp7-pyver eec1bdb (times inside sdim.dem._gc_paused)"),
    dict(id="A", cls="dependency version (cirq-core >= 1.8) + thin test tolerance", cond=lambda v: v["cirq-core"] >= (1, 8),
         test=r"^tests/test_tomography\.py::test_random_circuits\[", log=r"The sum of the amplitudes is not approximately 1",
         text="cirq-core 1.8 no longer renormalizes final_state_vector, so the complex64 reference drifts up to 1.14e-5 "
              "against the 1.1e-5 bound (about 15% per run of [1000-3]); fixed on wp7-pyver 2625c25 (complex128)"),
    dict(id="B", cls="test bug (time bound includes numba's first compile)",
         test=r"^tests/test_tableau_runner\.py::test_matches_gate_loop_at_large_dimension\[narrow-",
         log=r"assert time\.perf_counter\(\) - start < 20",
         text="a cold numba cache compiles the int32 narrow-copy kernels inside the 20 s bound (20-31 s; warm 0.03 s); "
              "fixed on wp7-pyver e9b329d (the bound leaves numba's compile events out)"),
]
SKIP_KNOWN = [
    dict(id="locator", file=r"tests/test_jit_modes\.py", reason=r"no NUMBA_CACHE_LOCATOR_CLASSES",
         text="expected: this numba has no NUMBA_CACHE_LOCATOR_CLASSES"),
]

SUMRE = re.compile(r"^=*\s*((?:\d+ (?:passed|failed|skipped|deselected|errors?|xfailed|xpassed|warnings?),? ?)+)(?:in [\d.]+s.*)?=*\s*$")


def counts(log):
    last = None
    for line in log.splitlines():
        line = line.strip()
        if SUMRE.match(line) or re.match(r"^=*\s*no tests ran", line):
            last = line
    return {("error" if k.startswith("error") else k): int(v)
            for v, k in re.findall(r"(\d+) (passed|failed|skipped|errors?|xfailed|xpassed)", last or "")}


def load_cell(c):
    d = M / "cells" / c
    jobs = [j for j in (d / "jobs.txt").read_text().split("\n") if j.strip() and j != "barrier"]
    res = {}
    for f in (d / "results").iterdir() if (d / "results").exists() else []:
        m = re.match(r"rc=(\S+) host=(\S+) secs=(\d+) job=(\S+) :: ?(.*)", f.read_text().strip())
        if m:
            log = (d / "logs" / (f.name + ".log"))
            res[m.group(4)] = dict(rc=m.group(1), host=m.group(2), secs=int(m.group(3)), last=m.group(5),
                                   log=log.read_text(errors="replace") if log.exists() else "", mtime=f.stat().st_mtime)
    versions = {}
    for s in sorted((d / "setup").glob("*.txt")) if (d / "setup").exists() else []:
        for line in s.read_text().splitlines():
            kind, _, js = line.partition(" ")
            try:
                versions.setdefault(kind, json.loads(js))
            except ValueError:
                pass
    if not versions and (d / "requirements.txt").exists():
        # No host finished this cell's setup: the versions it locked, marked as such in the Python column.
        lock = dict(re.findall(r"^([A-Za-z0-9_.-]+)==(\S+)", (d / "requirements.txt").read_text(), re.M))
        m = re.match(r"py(\d)(\d+)", c)
        versions["native"] = dict(lock, python=f"{m.group(1)}.{m.group(2)} (lock)" if m else "(lock)")
    claims = []
    for h in (d / "claims").glob("*/host") if (d / "claims").exists() else []:
        try:
            claims.append(int(h.read_text().split()[1]))
        except (IndexError, ValueError):
            pass
    errs = (d / "setup-errors.txt").read_text() if (d / "setup-errors.txt").exists() else ""
    return dict(jobs=jobs, res=res, versions=versions, start=min(claims, default=None), setup_errors=errs)


def prefix(job):
    target = job.split(":", 2)[2]
    return "shepherd/" if target.startswith("shepherd/") else ""


def failed_tests(job, log):
    out = []
    for m in re.finditer(r"^(FAILED|ERROR) (\S+)", log, re.M):
        out.append(prefix(job) + m.group(2))
    return out


def skip_lines(job, log):
    c = collections.Counter()
    for m in re.finditer(r"^SKIPPED \[(\d+)\] (\S+?):\d+: (.*)$", log, re.M):
        c[(prefix(job) + m.group(2), m.group(3).strip())] += int(m.group(1))
    return c


def classify_test(tid, v, log=""):
    for k in KNOWN:
        if "test" in k and re.search(k["test"], tid) and k.get("cond", lambda v: True)(v) and \
                ("log" not in k or re.search(k["log"], log)):
            return k
    return None


def classify_job(job, r, v):
    """(class, finding, note) for a job with rc != 0, or for a passing job with failed tests."""
    for k in KNOWN:
        if "job" in k and re.search(k["job"], job) and r["rc"] == k.get("rc", r["rc"]):
            return k["cls"], k["id"], k["text"]
    if r["rc"] in ("137", "-9"):
        return "environment", "killed", "SIGKILL (OOM in this user's per-node memory cgroup, or killed by hand)"
    if r["rc"] == "143":
        return "environment", "killed", "SIGTERM"
    if r["rc"] == "124":
        if v.get("numba", (99,)) < (0, 59):
            return "dependency", "F2", "timeout: numba < 0.59 compiles sdim's inline='always' kernels about 10x slower"
        return "environment", "timeout", "job timeout"
    tests = failed_tests(job, r["log"])
    if tests and all(classify_test(t, v, r["log"]) for t in tests):
        ks = {classify_test(t, v, r["log"])["id"]: classify_test(t, v, r["log"]) for t in tests}
        return "; ".join(sorted({k["cls"] for k in ks.values()})), "+".join(sorted(ks)), "; ".join(k["text"] for k in ks.values())
    return "UNCLASSIFIED", "-", "needs a root cause"


def vtuple(cell):
    vs = cell["versions"].get("native") or cell["versions"].get("pure") or {}
    return {k: ver(vs.get(k)) for k in ("numpy", "numba", "sympy", "cirq-core", "python")}, vs


def kind_of(job):
    p = job.split(":")
    if p[0] == "big":
        isa, xl, q = p[3].split("|")
        return f"fp-{'xlibm' if xl != 'none' else 'clean'}"
    return p[0]


cells = [c for c in (M / "cells.txt").read_text().split() if c]
data = {c: load_cell(c) for c in cells}
ref = data.get(REF)
P = print

P(f"# Python x dependency matrix: {M.name}\n")
cand = M / "cand"
P(f"- Candidate: {os.path.realpath(cand)}, COMMIT {(cand / 'COMMIT').read_text().strip()}")
sums = (cand / "SHA256SUMS").read_text() if (cand / "SHA256SUMS").exists() else ""
for line in sums.splitlines():
    P(f"  - sha256 {line.split()[0][:16]}... {line.split()[-1]}")
P(f"- Run directory: {M}; hosts: {', '.join(sorted({l.split()[0] for l in (M / 'hosts.txt').read_text().splitlines()})) if (M / 'hosts.txt').exists() else '-'}")
if (M / "STOP").exists():
    P("- The deadline stopped new claims: jobs without a result are listed as not run.")
P(f"- Reference cell for the differences: {REF}\n")

P("## Builds (native wheel per Python, sdist)\n")
for line in (M / "builds.txt").read_text().splitlines() if (M / "builds.txt").exists() else []:
    P(f"- {line}")

P("\n## Cells\n")
P("| cell | Python | numpy | numba / llvmlite | sympy | cirq-core | scipy | stim | results | rc=0 | native passed / skipped / failed | numba passed / skipped / failed | fp clean / xlibm rc=0 | stress + sstress | race | precompile s (native / numba) | cibw pure / nonative | wall min |")
P("|" + "---|" * 18)
failures = []
deltas = []
for c in cells:
    if c == "pkg":
        continue
    d = data[c]
    v, vs = vtuple(d)
    res = d["res"]
    tot = collections.Counter()
    for job, r in res.items():
        if job.startswith("t:"):
            for k, n in counts(r["log"]).items():
                tot[(job.split(":")[1], k)] += n
    by = collections.defaultdict(list)
    for job, r in res.items():
        by[kind_of(job)].append(r)
    ok = lambda k: f"{sum(r['rc'] == '0' for r in by[k])}/{len(by[k])}"
    st_ok = sum(r["rc"] == "0" and re.search(r"mismatches=0 errors=0", r["last"]) is not None for r in by["stress"] + by["sstress"])
    pc = {j.split(":")[1]: r for j, r in res.items() if j.startswith("pc:")}
    cb = {j.split(":")[1]: r for j, r in res.items() if j.startswith("cibw:")}
    wall = (max((r["mtime"] for r in res.values()), default=0) - d["start"]) / 60 if d["start"] and res else 0
    cnt = lambda m: f"{tot[(m, 'passed')]} / {tot[(m, 'skipped')]} / {tot[(m, 'failed')] + tot[(m, 'error')]}"
    P(f"| {c} | {vs.get('python', '-')} | {vs.get('numpy', '-')} | {vs.get('numba', '-')} / {vs.get('llvmlite', '-')} | "
      f"{vs.get('sympy', '-')} | {vs.get('cirq-core', '-')} | {vs.get('scipy', '-')} | {vs.get('stim', '-')} | "
      f"{len(res)}/{len(d['jobs'])} | {sum(r['rc'] == '0' for r in res.values())} | {cnt('native')} | {cnt('numba')} | "
      f"{ok('fp-clean')} / {ok('fp-xlibm')} | {st_ok}/{len(by['stress']) + len(by['sstress'])} | {ok('race')} | "
      f"{' / '.join(str(pc[m]['secs']) + ('' if pc[m]['rc'] == '0' else ' rc=' + pc[m]['rc']) if m in pc else '-' for m in ('native', 'numba'))}"
      f"{' (prewarmed)' if c in PREWARMED else ''} | "
      f"{' / '.join(('ok' if cb[m]['rc'] == '0' else 'rc=' + cb[m]['rc']) if m in cb else '-' for m in ('pure', 'nonative'))} | {wall:.0f} |")
    # Failures: non-zero jobs, and failed tests in any job.
    for job, r in sorted(res.items()):
        tests = failed_tests(job, r["log"]) if job.startswith(("t:", "cibw:", "race:")) else []
        bad_stress = job.startswith(("stress:", "sstress:")) and not re.search(r"mismatches=0 errors=0", r["last"])
        if r["rc"] != "0" or tests or bad_stress:
            cls, fid, note = classify_job(job, r, v)
            tail = "" if cls != "UNCLASSIFIED" else " / ".join(l.strip() for l in r["log"].strip().splitlines()[-4:])[:400]
            failures.append((c, job, r["rc"], len(tests), ", ".join(sorted({re.sub(r"\[.*", "", t) for t in tests}))[:300], cls, fid, note, tail))
    # Differences from the reference cell.
    if ref is not None and c != REF:
        for job, r in sorted(res.items()):
            rr = ref["res"].get(job)
            if rr is None:
                continue
            if r["rc"] in ("137", "-9", "143", "124"):
                cls, fid, _ = classify_job(job, r, v)
                deltas.append((c, job, rr["last"] or "-", r["last"] or "-",
                               f"not comparable: {cls} ({fid}), listed with the failures", True))
                continue
            if job.startswith(("t:", "cibw:")):
                a, b = counts(rr["log"]), counts(r["log"])
                if a == b:
                    continue
                notes = []
                sa, sb = skip_lines(job, rr["log"]), skip_lines(job, r["log"])
                explained = True
                for key in set(sa) | set(sb):
                    n = sb[key] - sa[key]
                    if n:
                        k = next((k for k in SKIP_KNOWN if re.search(k["file"], key[0]) and re.search(k["reason"], key[1])), None)
                        notes.append(f"{n:+d} skipped ({key[1][:80]})" + (f": {k['text']}" if k else ": UNEXPLAINED"))
                        explained &= k is not None
                nf = b.get("failed", 0) + b.get("error", 0) - a.get("failed", 0) - a.get("error", 0)
                if nf:
                    cls = classify_job(job, r, v)[1] if r["rc"] != "0" or failed_tests(job, r["log"]) else "-"
                    notes.append(f"{nf:+d} failed ({cls})")
                    explained &= cls not in ("-",) and "UNCLASSIFIED" not in cls
                rest = {k: b.get(k, 0) - a.get(k, 0) for k in set(a) | set(b)}
                if sum(sb[k] - sa[k] for k in set(sa) | set(sb)) != rest.get("skipped", 0):
                    notes.append("skip lines do not add up to the skipped count: UNEXPLAINED")
                    explained = False
                total_change = sum(b.values()) - sum(a.values())
                if total_change:
                    notes.append(f"{total_change:+d} tests collected: UNEXPLAINED")
                    explained = False
                if not notes:
                    notes.append("UNEXPLAINED")
                    explained = False
                deltas.append((c, job, a, b, "; ".join(notes), explained))
            elif job.startswith(("big:", "stress:", "sstress:")) and r["last"] != rr["last"]:
                deltas.append((c, job, rr["last"], r["last"], "summary line differs", False))

P("\nColumns: results = jobs with a result / jobs; fp = fingerprint jobs with `--check` passing; stress counts the jobs with "
  "`mismatches=0 errors=0`; precompile = seconds of `python -m sdim.precompile --processes 1` on a cold cache (warm in prewarmed cells, whose hosts ran it before their first job); cibw = "
  "the cibuildwheel test files with the pure wheel and no variable / with the native wheel and SDIM_NO_NATIVE=1.\n")

errs = [(c, data[c]["setup_errors"]) for c in cells if data[c]["setup_errors"]]
if errs:
    P("## Setup failures\n")
    for c, e in errs:
        P(f"- {c}:\n```\n{e.strip()[-1500:]}\n```")

P("## Failures and their classification\n")
if failures:
    P("| cell | job | rc | failed tests | tests | class | finding | note |")
    P("|---|---|---|---|---|---|---|---|")
    for c, job, rc, n, tests, cls, fid, note, tail in failures:
        P(f"| {c} | `{job}` | {rc} | {n} | {tests} | {cls} | {fid} | {note}{' :: ' + tail if tail else ''} |")
else:
    P("None.")
summary = collections.Counter(f[5] for f in failures)
P("\nBy class: " + (", ".join(f"{k}: {n}" for k, n in sorted(summary.items())) or "none"))

P(f"\n## Differences from {REF}\n")
if ref is None:
    P(f"No reference cell {REF} in this run.")
elif deltas:
    for c, job, a, b, note, ok in deltas:
        P(f"- {'' if ok else '**'}{c} `{job}`{'' if ok else '**'}: {a} -> {b}: {note}")
else:
    P("None: every pytest count, fingerprint, stress and race summary line equals the reference cell's.")

pkg = data.get("pkg")
if pkg:
    P("\n## Packaging (cell pkg)\n")
    for job in pkg["jobs"]:
        r = pkg["res"].get(job)
        if r is None:
            P(f"- `{job}`: not run")
            continue
        res_line = next((l for l in reversed(r["log"].splitlines()) if l.startswith("RESULT")), r["last"])
        P(f"- `{job}` rc={r['rc']} ({r['secs']} s): {res_line.removeprefix('RESULT ')}")

missing = [(c, j) for c in cells for j in data[c]["jobs"] if j not in data[c]["res"]]
P(f"\n## Not run: {len(missing)} jobs\n")
by_cell = collections.Counter(c for c, _ in missing)
for c, n in by_cell.items():
    P(f"- {c}: {n} ({', '.join([j for cc, j in missing if cc == c][:6])}{', ...' if n > 6 else ''})")

hyg = []
for c in cells:
    for job, r in data[c]["res"].items():
        if r["rc"] == "0" and job.startswith(("t:", "big:", "stress:", "sstress:", "pc:")):
            hits = [w for w in ("Traceback", "NumbaWarning", "FAILED") if w in r["log"]]
            if hits:
                hyg.append(f"{c} `{job}`: {', '.join(hits)}")
P(f"\n## Log hygiene: {len(hyg)} passing jobs whose log has Traceback, NumbaWarning or FAILED\n")
for h in hyg[:40]:
    P(f"- {h}")
