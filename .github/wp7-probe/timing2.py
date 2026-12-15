"""Timing-fix probe: variants of the two wall-clock tests, an A/B of the old, the first-fix and the new test files, and
the fork tests, on the installed wheel.

    python -P .github/wp7-probe/timing2.py --leg LEG --out probe-out [--runs 30] [--var-minutes 8]
                                           [--ab-minutes 5] [--fork-runs 20] [--fork-minutes 4]

Run from the root of the checkout after the wheel is installed (probe.py timing does that). `tests` is
the checkout's package, `sdim` the wheel (a fresh process stops with status 4 if it came from the checkout).

(a) VARIANTS, one fresh process per run. Exponent of tests/test_dem_tables.py::
    test_compile_time_is_near_linear_in_the_circuit_size (circuits chain_circuit(d, 60|480, tables),
    exponent = ln(t_large / t_small) / ln(len(large.operations) / len(small.operations)), limit < 1.35),
    kernels compiled first. Every call is timed with perf_counter (wall) and tests._timing.cpu_clock
    (cpu; wall again on Windows). A process of kind `seq` times 11 calls of the small circuit, then 11
    of the large one (the test as it is: best of 3); a process of kind `inter` times 15 rounds of one
    small and one large call. Trial 1 is the fresh process; trials 2 and 3 repeat it in the same
    process (warm). The exponent of a trial is taken over the first N calls of each size: seq N = 3
    (as it is), 7, 11; inter N = 7, 11, 15; with wall and with cpu. Names:
    expo_{plain|tables}_{seq|inter}_{wall|cpu}_N<n>[_warm], pooled over d in (3, 2147483629); the plain
    series run every round, the tables series every 6th round (they take about 3 s per process).
    Law test tests/test_law_oracle.py::test_expression_cost_does_not_grow_with_the_record_count: 6
    calls of law.propagate_fault in a fresh process, limit time_budget(1.0); law_{wall|cpu}_one is
    call 1 (the test as it is), _best3 the best of calls 1 to 3, with _warm the same from calls 4 to 6
    (singles: calls 4, 5, 6; best of 3: calls 4 to 6).
(b) A/B. Rounds of three real pytest invocations of the two plain exponent cases and the law test, each
    a fresh process: `old` = the files of b24 (3 calls, as before the fix), `v1` = the first fix (interleaved
    rounds, 11 rounds, best of 3 law calls) and `new` = tests/ (v1 plus a further batch of rounds after a
    pause when the exponent is not below the limit). The old and v1 files are in .github/wp7-probe/old-tests
    and are copied to tests/*_old.py and tests/*_v1.py for the phase; the order of the three rotates.
    ab_{old|v1|new}_{expo|law}: value 1 is a test that did not pass, limit 0.5 (over limit = failed).
    ab_{old|v1|new}_seconds: invocation time.
(c) FORK. Not on Windows: pytest tests/test_circuit_bulk.py -k fork, --fork-runs fresh processes in a
    row; per run rc, seconds and, if it failed, the last 15 lines.

Rounds are serial; no round starts when it might not end within its minutes (the runs are then cut and
the output says so). Writes OUT/timing-LEG.json and OUT/timing-LEG.md, prints one line per quantity,

    PROBE-TIMING leg=L quantity=Q n=N min=.. median=.. p90=.. max=.. limit=.. over_limit=K/N
    PROBE-FORK leg=L n=N failures=K min=.. median=.. max=..

and appends the markdown to $GITHUB_STEP_SUMMARY. Exit status 0 when the variants have data.
"""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.append(HERE)
import timing as base  # noqa: E402  stats, fmt, child_imports, the limit and the sizes

EXPONENT_LIMIT = base.EXPONENT_LIMIT
SIZES = base.SIZES
DS = base.DS
CHILD_TIMEOUT = base.CHILD_TIMEOUT
CLOCKS = ("wall", "cpu")
SEQ_SAMPLES, INTER_ROUNDS = 11, 15
NS = dict(seq=(3, 7, 11), inter=(7, 11, 15))
TRIALS = 3  # one fresh, two warm
TABLES_EVERY = 6
LAW_CALLS = 6
AB_EXPO = "test_compile_time_is_near_linear_in_the_circuit_size"
AB_LAW = "test_expression_cost_does_not_grow_with_the_record_count"
OLD_FILES = ("test_dem_tables", "test_law_oracle")
AB_VERSIONS = ("old", "v1", "new")
AB_SUFFIX = {"old": "_old", "v1": "_v1", "new": ""}
OUTCOME_RE = re.compile(r"^(\S+::\S+) (PASSED|FAILED|ERROR)\b")


def expo_value(trial, ratio, clock, n):
    """The exponent of one trial from the first N calls of each size; NaN when a time is not positive."""
    t_small = min(x[clock] for x in trial["small"][:n])
    t_large = min(x[clock] for x in trial["large"][:n])
    if not (t_small > 0 and t_large > 0):
        return math.nan
    return math.log(t_large / t_small) / math.log(ratio)


def expo_series(tables):
    return "tables" if tables else "plain"


def quantities(results, law_limit, ab_runs=()):
    """The (name, values, limit) rows of the variants, the A/B and the law test."""
    rows = []
    for tables in (False, True):
        for kind in ("seq", "inter"):
            runs = [r for r in results.get("expo", []) if r["kind"] == kind and r["tables"] == tables]
            for ci, clock in enumerate(CLOCKS):
                for n in NS[kind]:
                    name = f"expo_{expo_series(tables)}_{kind}_{clock}_N{n}"
                    cold = [expo_value(r["trials"][0], r["ratio"], ci, n) for r in runs]
                    warm = [expo_value(t, r["ratio"], ci, n) for r in runs for t in r["trials"][1:]]
                    if cold:
                        rows.append((name, cold, EXPONENT_LIMIT))
                    if warm:
                        rows.append((name + "_warm", warm, EXPONENT_LIMIT))
    law = results.get("law", [])
    for ci, clock in enumerate(CLOCKS):
        if law:
            rows.append((f"law_{clock}_one", [r["calls"][0][ci] for r in law], law_limit))
            rows.append((f"law_{clock}_best3", [min(c[ci] for c in r["calls"][:3]) for r in law], law_limit))
            rows.append((f"law_{clock}_one_warm", [c[ci] for r in law for c in r["calls"][3:]], law_limit))
            rows.append((f"law_{clock}_best3_warm", [min(c[ci] for c in r["calls"][3:]) for r in law], law_limit))
    for version in AB_VERSIONS:
        mine = [r for r in ab_runs if r["version"] == version]
        for label, token in (("expo", AB_EXPO), ("law", AB_LAW)):
            values = [0.0 if outcome == "PASSED" else 1.0
                      for r in mine for test, outcome in r["outcomes"].items() if token in test]
            # a test that is missing from a run (a crash before it) is a failure too
            values += [1.0] * sum(token not in " ".join(r["outcomes"]) for r in mine)
            if values:
                rows.append((f"ab_{version}_{label}", values, 0.5))
        if mine:
            rows.append((f"ab_{version}_seconds", [r["seconds"] for r in mine], None))
    return rows


def parse_outcomes(text):
    """{test id: PASSED|FAILED|ERROR} from the -v lines of a pytest run."""
    outcomes = {}
    for line in text.splitlines():
        m = OUTCOME_RE.match(line.strip())
        if m:
            outcomes[m.group(1)] = m.group(2)
    return outcomes


def fork_stats(runs):
    """The PROBE-FORK numbers of a list of {rc, seconds} records."""
    seconds = sorted(r["seconds"] for r in runs)
    n = len(seconds)
    return dict(n=n, failures=sum(r["rc"] != 0 for r in runs), min=seconds[0] if n else None,
                median=seconds[n // 2] if n else None, max=seconds[-1] if n else None)


# ---------------------------------------------------------------------------------------------
# The fresh process of one run: `timing2.py child expo KIND D TABLES` or `timing2.py child law`.
def child_expo(kind, d, tables):
    sdim = base.child_imports()
    import tests.test_dem_tables as T
    from sdim.dem import DetectorErrorModel
    from tests._timing import cpu_clock
    small, large = T.chain_circuit(d, SIZES[0], tables), T.chain_circuit(d, SIZES[1], tables)
    DetectorErrorModel.from_circuit(T.chain_circuit(d, 2, tables))  # compile the kernels first

    def call(circuit):
        wall, cpu = time.perf_counter(), cpu_clock()
        DetectorErrorModel.from_circuit(circuit)
        cpu_end, wall_end = cpu_clock(), time.perf_counter()
        return wall_end - wall, cpu_end - cpu

    def block():
        if kind == "seq":
            return dict(small=[call(small) for _ in range(SEQ_SAMPLES)], large=[call(large) for _ in range(SEQ_SAMPLES)])
        trial = dict(small=[], large=[])
        for _ in range(INTER_ROUNDS):
            trial["small"].append(call(small))
            trial["large"].append(call(large))
        return trial

    return dict(kind=kind, d=d, tables=tables, ratio=len(large.operations) / len(small.operations),
                trials=[block() for _ in range(TRIALS)], sdim=sdim.__file__)


def child_law():
    sdim = base.child_imports()
    import tests.test_law_oracle  # noqa: F401  what pytest has imported before the test runs
    from sdim import Circuit
    from tests import _law as law
    from tests._timing import cpu_clock
    c = Circuit(1, 3)
    c.add_gate("RESET", 0)
    for _ in range(5000):
        c.add_gate("M", 0)
        c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[0] + 2 * rec[4999] - rec[-2]")
    calls, correct = [], True
    for _ in range(LAW_CALLS):
        wall, cpu = time.perf_counter(), cpu_clock()
        right = law.propagate_fault(c, 1, {0: (1, 0)}) == (1,) * 5000 + (2,)
        cpu_end, wall_end = cpu_clock(), time.perf_counter()
        calls.append((wall_end - wall, cpu_end - cpu))
        correct = correct and right
    return dict(calls=calls, correct=correct, sdim=sdim.__file__)


def child_main(argv):
    record = child_expo(argv[1], int(argv[2]), argv[3] == "1") if argv[0] == "expo" else child_law()
    print("TIMING-CHILD " + json.dumps(record), flush=True)
    return 0


# ---------------------------------------------------------------------------------------------
def spawn(kind, mode=None, d=None, tables=None):
    """One fresh process; returns (record or None, error or None)."""
    cmd = [sys.executable, "-P", os.path.abspath(__file__), "child", kind]
    if kind == "expo":
        cmd += [mode, str(d), "1" if tables else "0"]
    try:
        done = subprocess.run(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=CHILD_TIMEOUT)
    except subprocess.TimeoutExpired:
        return None, f"timeout after {CHILD_TIMEOUT} s"
    for line in done.stdout.splitlines():
        if line.startswith("TIMING-CHILD "):
            return json.loads(line[len("TIMING-CHILD "):]), None
    tail = " | ".join((done.stdout + done.stderr).strip().splitlines()[-5:])
    return None, f"rc={done.returncode}: {tail}"


def rounds_loop(label, runs, minutes, one_round, clock=time.time):
    """Call one_round(no) for no in range(runs) unless the next might not end within MINUTES (judged by
    1.2 x the slowest round so far); returns (round seconds, cut)."""
    durations, begin, cut = [], clock(), False
    for no in range(runs):
        if durations and clock() + 1.2 * max(durations) > begin + minutes * 60:
            cut = True
            break
        began = clock()
        one_round(no)
        durations.append(clock() - began)
        if no % 5 == 0 or no == runs - 1:
            print(f"TIMING-PROGRESS phase={label} round={no + 1}/{runs} last_round_seconds={durations[-1]:.1f} "
                  f"elapsed_seconds={clock() - begin:.0f}", flush=True)
    return durations, cut


def collect_variants(runs, minutes, spawn_fn=None):
    spawn_fn = spawn_fn or spawn
    results, failures = dict(expo=[], law=[]), []

    def one_round(no):
        jobs = [("expo", kind, d, False) for kind in ("seq", "inter") for d in DS]
        if no % TABLES_EVERY == 0:
            jobs += [("expo", kind, d, True) for kind in ("seq", "inter") for d in DS]
        jobs.append(("law", None, None, None))
        for kind, mode, d, tables in jobs:
            record, error = spawn_fn(kind, mode, d, tables)
            if record is None:
                failures.append(dict(job=f"{kind} {mode} {d} {tables}", round=no, error=error))
                print(f"TIMING-FAILURE job={kind} {mode} {d} {tables} round={no}: {error}", flush=True)
            else:
                results[kind].append(record)

    durations, cut = rounds_loop("variants", runs, minutes, one_round)
    return results, failures, durations, cut


def run_pytest(args, env=None):
    start = time.time()
    cmd = [sys.executable, "-P", "-m", "pytest", "-p", "no:cacheprovider", "--import-mode=append",
           "-p", "wp7_probe_where"] + args
    env = dict(os.environ, PYTHONPATH=HERE)
    try:
        done = subprocess.run(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=CHILD_TIMEOUT)
        return done.returncode, (done.stdout + done.stderr), time.time() - start
    except subprocess.TimeoutExpired as e:
        return -9, f"timeout after {CHILD_TIMEOUT} s", time.time() - start


def ab_targets(version):
    suffix = AB_SUFFIX[version]
    return [f"tests/test_dem_tables{suffix}.py::{AB_EXPO}[{d}-False]" for d in DS] + \
           [f"tests/test_law_oracle{suffix}.py::{AB_LAW}"]


def collect_ab(runs, minutes, runner=None):
    runner = runner or run_pytest
    copied = []
    try:
        for stem in OLD_FILES:
            for version in ("old", "v1"):
                name = stem + AB_SUFFIX[version] + ".py"
                target = os.path.join(ROOT, "tests", name)
                shutil.copyfile(os.path.join(HERE, "old-tests", name), target)
                copied.append(target)
        results = []

        def one_round(no):
            for version in AB_VERSIONS[no % 3:] + AB_VERSIONS[:no % 3]:
                rc, text, seconds = runner(["-v", "--tb=short", "-rfE"] + ab_targets(version))
                outcomes = parse_outcomes(text)
                record = dict(version=version, round=no, rc=rc, seconds=round(seconds, 2), outcomes=outcomes)
                if rc != 0:
                    record["tail"] = text.strip().splitlines()[-15:]
                    print(f"TIMING-AB-FAILURE version={version} round={no} rc={rc}: " + " | ".join(record["tail"]), flush=True)
                results.append(record)

        durations, cut = rounds_loop("ab", runs, minutes, one_round)
        return results, durations, cut
    finally:
        for target in copied:
            try:
                os.remove(target)
            except OSError:
                pass


def collect_fork(runs, minutes, runner=None):
    """(records, cut, skipped): the fork tests, RUNS fresh processes in a row; none on Windows."""
    if sys.platform == "win32":
        return [], False, True
    runner = runner or run_pytest
    records = []

    def one_round(no):
        rc, text, seconds = runner(["-q", "tests/test_circuit_bulk.py", "-k", "fork"])
        lines = text.strip().splitlines()
        record = dict(run=no, rc=rc, seconds=round(seconds, 2), last=lines[-1] if lines else "")
        if rc != 0:
            record["tail"] = lines[-15:]
            print(f"PROBE-FORK-FAILURE run={no} rc={rc}: " + " | ".join(record["tail"]), flush=True)
        records.append(record)

    _, cut = rounds_loop("fork", runs, minutes, one_round)
    return records, cut, False


# ---------------------------------------------------------------------------------------------
def timing_lines(leg, rows):
    return [(f"PROBE-TIMING leg={leg} quantity={name} n={s['n']} min={base.fmt(s['min'])} "
             f"median={base.fmt(s['median'])} p90={base.fmt(s['p90'])} max={base.fmt(s['max'])} "
             f"limit={base.fmt(limit)} over_limit={s['over_limit']}/{s['n']}")
            for name, values, limit in rows if limit is not None for s in [base.stats(values, limit)]]


def fork_line(leg, fork, cut, skipped):
    if skipped:
        return f"PROBE-FORK leg={leg} skipped=yes (no os.fork on Windows)"
    s = fork_stats(fork)
    return (f"PROBE-FORK leg={leg} n={s['n']} failures={s['failures']} min={base.fmt(s['min'])} "
            f"median={base.fmt(s['median'])} max={base.fmt(s['max'])} cut={'yes' if cut else 'no'}")


def markdown(leg, rows, header, fork_text):
    text = [f"### wp7-probe timing-fix {leg}", "", header, "", fork_text, "",
            "| quantity | n | min | median | p90 | max | limit | over limit |", "|---|---|---|---|---|---|---|---|"]
    for name, values, limit in rows:
        s = base.stats(values, limit)
        over = "-" if limit is None else f"{s['over_limit']}/{s['n']}"
        text.append(f"| {name} | {s['n']} | {base.fmt(s['min'])} | {base.fmt(s['median'])} | {base.fmt(s['p90'])} | "
                    f"{base.fmt(s['max'])} | {base.fmt(limit)} | {over} |")
    text += ["", "expo_* are fitted exponents (limit 1.35), law_* seconds (limit time_budget(1.0)); seq = 11 calls of "
                 "the small circuit then 11 of the large one, inter = 15 rounds of one small and one large call; "
                 "N = calls used per size; _warm = trials 2 and 3 of the same process; ab_* is 1 for a test that "
                 "did not pass (limit 0.5), ab_*_seconds the time of the invocation.", ""]
    return "\n".join(text)


def write_outputs(args, law_limit, st, started):
    """Writes timing-LEG.json and .md from the state so far (after every phase, so that a cut loses only the
    phase that was running); returns (rows, fork_text, wrong)."""
    results, ab_runs, fork = st["results"], st["ab_runs"], st["fork"]
    rows = quantities(results, law_limit, ab_runs)
    scale = os.environ.get("SDIM_TEST_TIME_SCALE", "")
    fork_text = fork_line(args.leg, fork, st["fork_cut"], st["fork_skipped"]) if st["fork_done"] else "fork: not run yet"
    wrong = sum(not r["correct"] for r in results["law"])
    os.makedirs(args.out, exist_ok=True)
    record = dict(leg=args.leg, rounds=len(st["durations"]), runs_requested=args.runs, minutes_budget=args.var_minutes,
                  cut=st["cut"], seconds=round(time.time() - started, 1),
                  round_seconds=[round(x, 2) for x in st["durations"]], failures=st["failures"], law_limit=law_limit,
                  exponent_limit=EXPONENT_LIMIT, time_scale_env=scale, python=sys.version.split()[0],
                  platform=sys.platform, variant_seconds=round(st["var_seconds"], 1),
                  ab=dict(rounds=len(st["ab_durations"]), runs_requested=args.runs, minutes_budget=args.ab_minutes,
                          cut=st["ab_cut"], seconds=round(st["ab_seconds"], 1), runs=ab_runs),
                  fork=dict(skipped=st["fork_skipped"], cut=st["fork_cut"], seconds=round(st["fork_seconds"], 1),
                            runs=fork, **(fork_stats(fork) if fork else {})),
                  quantities=[dict(name=name, **base.stats(values, limit)) for name, values, limit in rows],
                  raw=results)
    with open(os.path.join(args.out, f"timing-{args.leg}.json"), "w", encoding="utf-8") as f:
        json.dump(record, f)
    header = (f"variants: {len(st['durations'])} of {args.runs} rounds in {st['var_seconds']:.0f} s"
              + (" (CUT)" if st["cut"] else "") + f"; A/B: {len(st['ab_durations'])} of {args.runs} rounds in "
              f"{st['ab_seconds']:.0f} s" + (" (CUT)" if st["ab_cut"] else "") + f"; {len(st['failures'])} failed "
              "processes" + (f"; SDIM_TEST_TIME_SCALE={scale}" if scale else "")
              + f"; Python {sys.version.split()[0]} on {sys.platform}")
    with open(os.path.join(args.out, f"timing-{args.leg}.md"), "w", encoding="utf-8") as f:
        f.write(markdown(args.leg, rows, header, fork_text))
    return rows, fork_text, wrong


def main(argv):
    if argv and argv[0] == "child":
        return child_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--leg", default=os.environ.get("LEG", "local"))
    parser.add_argument("--out", default=os.path.join(ROOT, "probe-out"))
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--var-minutes", type=float, default=8.0)
    parser.add_argument("--ab-minutes", type=float, default=5.0)
    parser.add_argument("--fork-runs", type=int, default=20)
    parser.add_argument("--fork-minutes", type=float, default=4.0)
    args = parser.parse_args(argv)
    sys.path.append(ROOT)
    from tests._timing import time_budget
    law_limit = time_budget(1.0)
    started = time.time()
    st = dict(results=dict(expo=[], law=[]), failures=[], durations=[], cut=False, var_seconds=0.0, ab_runs=[],
              ab_durations=[], ab_cut=False, ab_seconds=0.0, fork=[], fork_cut=False, fork_skipped=False,
              fork_seconds=0.0, fork_done=False)
    began = time.time()
    st["results"], st["failures"], st["durations"], st["cut"] = collect_variants(args.runs, args.var_minutes)
    st["var_seconds"] = time.time() - began
    write_outputs(args, law_limit, st, started)
    began = time.time()
    st["ab_runs"], st["ab_durations"], st["ab_cut"] = collect_ab(args.runs, args.ab_minutes)
    st["ab_seconds"] = time.time() - began
    write_outputs(args, law_limit, st, started)
    began = time.time()
    st["fork"], st["fork_cut"], st["fork_skipped"] = collect_fork(args.fork_runs, args.fork_minutes)
    st["fork_seconds"], st["fork_done"] = time.time() - began, True
    rows, fork_text, wrong = write_outputs(args, law_limit, st, started)
    for line in timing_lines(args.leg, rows):
        print(line, flush=True)
    print(f"PROBE-TIMING-RUNS leg={args.leg} variant_rounds={len(st['durations'])}/{args.runs} "
          f"variant_cut={'yes' if st['cut'] else 'no'} ab_rounds={len(st['ab_durations'])}/{args.runs} "
          f"ab_cut={'yes' if st['ab_cut'] else 'no'} failed_processes={len(st['failures'])} "
          f"variant_seconds={st['var_seconds']:.0f} ab_seconds={st['ab_seconds']:.0f} "
          f"fork_seconds={st['fork_seconds']:.0f}", flush=True)
    print(fork_text, flush=True)
    if wrong:
        print(f"TIMING-ERROR leg={args.leg}: law.propagate_fault returned a wrong result in {wrong} runs", flush=True)
    with open(os.path.join(args.out, f"timing-{args.leg}.md"), encoding="utf-8") as f:
        text = f.read()
    print(text, flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text + "\n")
    return 0 if st["results"]["expo"] and st["results"]["law"] and not wrong else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
