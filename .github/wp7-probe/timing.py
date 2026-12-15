"""Timing of the two wall-clock tests that failed on hosted macOS arm64, on the installed wheel.

    python -P .github/wp7-probe/timing.py --leg LEG --out probe-out [--runs 30] [--minutes 7]

Run from the root of the checkout, after the wheel is installed (probe.py timing does that). The
checkout is appended to sys.path, behind site-packages, so `sdim` is the wheel and `tests` is the
checkout's package; a fresh process stops with status 4 if sdim came from the checkout.

(A) tests/test_dem_tables.py::test_compile_time_is_near_linear_in_the_circuit_size: the circuits
    chain_circuit(d, 60, tables) and chain_circuit(d, 480, tables), kernels compiled by a 2-round
    circuit first, the best of N timings of DetectorErrorModel.from_circuit for each size,
    exponent = ln(t_large / t_small) / ln(len(large.operations) / len(small.operations)), limit
    < 1.35, for d in (3, 2147483629) and tables in (False, True). One fresh process per run takes
    1 + WARM_TRIALS trials of 7 samples per size (small first, then large, as the test does); the
    first trial is the fresh-process measurement, and from its samples N=3 is the min of the first
    3 (the test as it is) and N=7 the min of all 7 (the candidate fix); trials 2 to 1 + WARM_TRIALS
    are the warm repeats of the same process.
(B) tests/test_law_oracle.py::test_expression_cost_does_not_grow_with_the_record_count: 5000 x
    (M, DETECTOR) then LOGICAL_OBSERVABLE; the time of law.propagate_fault(c, 1, {0: (1, 0)}) ==
    (1,) * 5000 + (2,), limit time_budget(1.0). One fresh process per run makes 6 calls: the
    first is cold, calls 2 to 6 are warm.

The runs are serial, in rounds of one fresh process per series, so that every series has the same
n; no new round starts when it might not end within --minutes (the number of runs is then cut, and
the output says so). Every process is waited for with a timeout; nothing is signalled here except
by subprocess itself when that timeout expires. Writes OUT/timing-LEG.json (every raw value) and
OUT/timing-LEG.md, prints one line per quantity,

    PROBE-TIMING leg=L quantity=Q n=N min=.. median=.. p90=.. max=.. limit=.. over_limit=K/N

and appends the markdown to $GITHUB_STEP_SUMMARY. Exit status 0 when every series has data.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EXPONENT_LIMIT = 1.35
SIZES = (60, 480)
SAMPLES = 7  # per size and trial; N=3 uses the first 3
WARM_TRIALS = 2
DS = (3, 2147483629)
LAW_CALLS = 6
CHILD_TIMEOUT = 180


def stats(values, limit=None):
    xs = sorted(values)
    n = len(xs)

    def quantile(q):
        k = (n - 1) * q
        low = int(math.floor(k))
        high = min(low + 1, n - 1)
        return xs[low] + (xs[high] - xs[low]) * (k - low)

    row = dict(n=n, min=xs[0], median=quantile(0.5), p90=quantile(0.9), max=xs[-1], limit=limit)
    # The tests assert `value < limit`: anything else, a NaN too, is over.
    row["over_limit"] = None if limit is None else sum(not x < limit for x in xs)
    return row


def exponent(trial, ratio, n):
    t_small, t_large = min(trial["small"][:n]), min(trial["large"][:n])
    return math.log(t_large / t_small) / math.log(ratio)


def series_name(d, tables):
    return f"expo_d{d}_{'tables' if tables else 'plain'}"


def quantities(results, law_limit):
    """The quantities of RESULTS = {series: [child record, ...]}, as a list of (name, values, limit)."""
    rows = []
    for d in DS:
        for tables in (False, True):
            name = series_name(d, tables)
            runs = results.get(name, [])
            for n in (3, 7):
                first = [exponent(r["trials"][0], r["ratio"], n) for r in runs]
                warm = [exponent(t, r["ratio"], n) for r in runs for t in r["trials"][1:]]
                if first:
                    rows.append((f"{name}_N{n}", first, EXPONENT_LIMIT))
                if warm:
                    rows.append((f"{name}_N{n}_warm", warm, EXPONENT_LIMIT))
            for n in (3, 7):
                for size in ("small", "large"):
                    values = [min(r["trials"][0][size][:n]) for r in runs]
                    if values:
                        rows.append((f"t{size}_{name}_N{n}", values, None))
    runs = results.get("law", [])
    if runs:
        rows.append(("law_cold", [r["times"][0] for r in runs], law_limit))
        rows.append(("law_warm", [t for r in runs for t in r["times"][1:]], law_limit))
    return rows


def fmt(x):
    return "-" if x is None else f"{x:.6g}"


def timing_lines(leg, rows):
    lines = []
    for name, values, limit in rows:
        s = stats(values, limit)
        common = (f"leg={leg} quantity={name} n={s['n']} min={fmt(s['min'])} median={fmt(s['median'])} "
                  f"p90={fmt(s['p90'])} max={fmt(s['max'])}")
        if limit is None:
            lines.append(f"PROBE-TIMING-DETAIL {common}")
        else:
            lines.append(f"PROBE-TIMING {common} limit={fmt(limit)} over_limit={s['over_limit']}/{s['n']}")
    return lines


def markdown(leg, rows, header):
    text = [f"### wp7-probe timing {leg}", "", header, "",
            "| quantity | n | min | median | p90 | max | limit | over limit |", "|---|---|---|---|---|---|---|---|"]
    for name, values, limit in rows:
        s = stats(values, limit)
        over = "-" if limit is None else f"{s['over_limit']}/{s['n']}"
        text.append(f"| {name} | {s['n']} | {fmt(s['min'])} | {fmt(s['median'])} | {fmt(s['p90'])} | "
                    f"{fmt(s['max'])} | {fmt(limit)} | {over} |")
    text += ["", "expo_* are the fitted exponents (dimensionless), tsmall/tlarge and law_* are seconds; _N3 = the "
                 "test as it is, _N7 = best of 7, _warm = the repeats in the same process; tsmall/tlarge have no "
                 "limit.", ""]
    return "\n".join(text)


# ---------------------------------------------------------------------------------------------
# The fresh process of one run: `timing.py child expo D TABLES` or `timing.py child law`.
def child_imports():
    sys.path.append(ROOT)  # behind site-packages: the wheel's sdim, the checkout's tests
    import sdim
    root = os.path.normcase(os.path.realpath(ROOT)) + os.sep
    if os.path.normcase(os.path.realpath(sdim.__file__)).startswith(root):
        print(f"TIMING-ERROR sdim was imported from the checkout: {sdim.__file__}", flush=True)
        sys.exit(4)
    return sdim


def child_expo(d, tables):
    sdim = child_imports()
    import tests.test_dem_tables as T
    from sdim.dem import DetectorErrorModel
    small, large = T.chain_circuit(d, SIZES[0], tables), T.chain_circuit(d, SIZES[1], tables)
    DetectorErrorModel.from_circuit(T.chain_circuit(d, 2, tables))  # compile the kernels first

    def samples(circuit):
        values = []
        for _ in range(SAMPLES):
            start = time.perf_counter()
            DetectorErrorModel.from_circuit(circuit)
            values.append(time.perf_counter() - start)
        return values

    trials = [dict(small=samples(small), large=samples(large)) for _ in range(1 + WARM_TRIALS)]
    return dict(d=d, tables=tables, ratio=len(large.operations) / len(small.operations), trials=trials,
                sdim=sdim.__file__)


def child_law():
    sdim = child_imports()
    import tests.test_law_oracle  # noqa: F401  what pytest has imported before the test runs
    from sdim import Circuit
    from tests import _law as law
    c = Circuit(1, 3)
    c.add_gate("RESET", 0)
    for _ in range(5000):
        c.add_gate("M", 0)
        c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[0] + 2 * rec[4999] - rec[-2]")
    times, correct = [], True
    for _ in range(LAW_CALLS):
        start = time.perf_counter()
        right = law.propagate_fault(c, 1, {0: (1, 0)}) == (1,) * 5000 + (2,)  # inside the timing, as in the test
        times.append(time.perf_counter() - start)
        correct = correct and right
    return dict(times=times, correct=correct, sdim=sdim.__file__)


def child_main(argv):
    record = child_expo(int(argv[1]), argv[2] == "1") if argv[0] == "expo" else child_law()
    print("TIMING-CHILD " + json.dumps(record), flush=True)
    return 0


# ---------------------------------------------------------------------------------------------
def spawn(kind, d=None, tables=None):
    """One fresh process; returns (record or None, error or None, seconds)."""
    cmd = [sys.executable, "-P", os.path.abspath(__file__), "child", kind]
    if kind == "expo":
        cmd += [str(d), "1" if tables else "0"]
    start = time.time()
    try:
        done = subprocess.run(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=CHILD_TIMEOUT)
    except subprocess.TimeoutExpired:
        return None, f"timeout after {CHILD_TIMEOUT} s", time.time() - start
    for line in done.stdout.splitlines():
        if line.startswith("TIMING-CHILD "):
            return json.loads(line[len("TIMING-CHILD "):]), None, time.time() - start
    tail = " | ".join((done.stdout + done.stderr).strip().splitlines()[-5:])
    return None, f"rc={done.returncode}: {tail}", time.time() - start


def series_list():
    return [(series_name(d, tables), "expo", d, tables) for d in DS for tables in (False, True)] + \
           [("law", "law", None, None)]


def collect(runs, minutes, spawn_fn=None, clock=time.time):
    """Rounds of one fresh process per series until RUNS rounds are done or the next round might not
    end within MINUTES. Returns (results, failures, rounds, seconds of each round, cut)."""
    spawn_fn = spawn_fn or spawn
    results = {name: [] for name, *_ in series_list()}
    failures, durations = [], []
    begin = clock()
    cut = False
    for round_no in range(runs):
        # a round must fit, judged by the slowest round so far (the first one always runs)
        if durations and clock() + 1.2 * max(durations) > begin + minutes * 60:
            cut = True
            break
        began = clock()
        for name, kind, d, tables in series_list():
            record, error, _ = spawn_fn(kind, d, tables)
            if record is None:
                failures.append(dict(series=name, round=round_no, error=error))
                print(f"TIMING-FAILURE series={name} round={round_no}: {error}", flush=True)
            else:
                results[name].append(record)
        durations.append(clock() - began)
        if round_no % 5 == 0 or round_no == runs - 1:
            print(f"TIMING-PROGRESS round={round_no + 1}/{runs} last_round_seconds={durations[-1]:.1f} "
                  f"elapsed_seconds={clock() - begin:.0f}", flush=True)
    return results, failures, len(durations), durations, cut


def main(argv):
    if argv and argv[0] == "child":
        return child_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--leg", default=os.environ.get("LEG", "local"))
    parser.add_argument("--out", default=os.path.join(ROOT, "probe-out"))
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--minutes", type=float, default=7.0)
    args = parser.parse_args(argv)
    sys.path.append(ROOT)
    from tests._timing import time_budget
    law_limit = time_budget(1.0)
    started = time.time()
    results, failures, rounds, durations, cut = collect(args.runs, args.minutes)
    rows = quantities(results, law_limit)
    scale = os.environ.get("SDIM_TEST_TIME_SCALE", "")
    header = (f"{rounds} of {args.runs} rounds (one fresh process per series in each) in {time.time() - started:.0f} s, "
              f"budget {args.minutes:g} min" + (", CUT: the number of runs was reduced to fit it" if cut else "")
              + f"; {len(failures)} failed processes" + (f"; SDIM_TEST_TIME_SCALE={scale}" if scale else "")
              + f"; Python {sys.version.split()[0]} on {sys.platform}")
    for line in timing_lines(args.leg, rows):
        print(line, flush=True)
    print(f"PROBE-TIMING-RUNS leg={args.leg} rounds={rounds}/{args.runs} cut={'yes' if cut else 'no'} "
          f"failed_processes={len(failures)} seconds={time.time() - started:.0f}", flush=True)
    wrong = sum(not r["correct"] for r in results["law"])
    if wrong:
        print(f"TIMING-ERROR leg={args.leg}: law.propagate_fault returned a wrong result in {wrong} runs", flush=True)
    os.makedirs(args.out, exist_ok=True)
    record = dict(leg=args.leg, rounds=rounds, runs_requested=args.runs, minutes_budget=args.minutes, cut=cut,
                  seconds=round(time.time() - started, 1), round_seconds=[round(x, 2) for x in durations],
                  failures=failures, law_limit=law_limit, exponent_limit=EXPONENT_LIMIT, time_scale_env=scale,
                  python=sys.version.split()[0], platform=sys.platform, samples_per_size=SAMPLES,
                  warm_trials=WARM_TRIALS,
                  quantities=[dict(name=name, **stats(values, limit)) for name, values, limit in rows],
                  raw=results)
    with open(os.path.join(args.out, f"timing-{args.leg}.json"), "w", encoding="utf-8") as f:
        json.dump(record, f)
    text = markdown(args.leg, rows, header)
    with open(os.path.join(args.out, f"timing-{args.leg}.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text, flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text + "\n")
    return 0 if all(results.values()) and not wrong else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
