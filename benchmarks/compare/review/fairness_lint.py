"""
Read-only fairness lint for the comparison harness (no timing, no network, no writes).

Check 1: in adapters/sdim_adapter.py, a compile-family step (dem, frame_compile, dem_compile,
decoder_compile) must not time a callable that closes over an object built outside the timed
per-repetition callable from the context's cache (_circuit, _dem, _program, _dem_sampler, _decoder,
ctx.get).  Building the object inside the callable (to_sdim(...), or a *_fresh helper) is fine.
Check 2: the summary table of benchmarks/COMPARISON.md ("Warm wins / compared", range, first-call
losses) must equal what recount.py computes from compare/results/*.json.

Usage: python fairness_lint.py [--skip-table]      exit status 1 when any check fails.
"""
import ast
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMPARE = HERE.parent
ADAPTER = COMPARE / "adapters" / "sdim_adapter.py"
COMPARISON = COMPARE.parent / "COMPARISON.md"
COMPILE_STEPS = {"step_dem", "step_frame_compile", "step_dem_compile", "step_decoder_compile"}
CACHED_GETTERS = {"_circuit", "_dem", "_program", "_dem_sampler", "_decoder", "get"}
FRESH_BUILDERS = {"to_sdim"}


def _is_cached_getter(call):
    name = _call_name(call)
    if name == "get":   # only ctx.get(...); dict.get on settings is not a cache
        return isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and call.func.value.id == "ctx"
    return name in CACHED_GETTERS


def _call_name(node):
    f = node.func
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None


def lint_adapter():
    problems = []
    tree = ast.parse(ADAPTER.read_text())
    for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in COMPILE_STEPS):
        outer = {}   # name -> line, for names assigned from a cached getter outside any lambda
        for st in ast.walk(fn):
            if isinstance(st, ast.Assign) and isinstance(st.value, ast.Call) and _is_cached_getter(st.value):
                for t in st.targets:
                    if isinstance(t, ast.Name):
                        outer[t.id] = st.lineno
        for call in (n for n in ast.walk(fn) if isinstance(n, ast.Call) and _call_name(n) == "time_call"):
            fn_arg = call.args[0] if call.args else None
            if not isinstance(fn_arg, ast.Lambda):
                problems.append(f"{ADAPTER.name}:{call.lineno}: {fn.name}: time_call argument is not a lambda; cannot verify")
                continue
            inner_calls = {_call_name(n) for n in ast.walk(fn_arg.body) if isinstance(n, ast.Call)}
            builds_fresh = bool(inner_calls & FRESH_BUILDERS) or any(c and c.endswith("_fresh") for c in inner_calls)
            used = {n.id: outer[n.id] for n in ast.walk(fn_arg.body) if isinstance(n, ast.Name) and n.id in outer}
            direct = {_call_name(n) for n in ast.walk(fn_arg.body) if isinstance(n, ast.Call) and _is_cached_getter(n)}
            if (used or direct) and not builds_fresh:
                what = ", ".join(f"{k} (built line {v})" for k, v in used.items()) or ", ".join(sorted(direct))
                problems.append(f"{ADAPTER.name}:{call.lineno}: {fn.name} times a cached object outside the "
                                f"per-repetition loop: {what}")
    return problems


def recount_rows():
    out = subprocess.run([sys.executable, str(HERE / "recount.py")], capture_output=True, text=True, check=True).stdout
    rows = {}
    for line in out.splitlines():
        m = re.match(r"(\S+)\s+(\S+)\s+wins\s+(\d+)/\s*(\d+).*ratio ([\d.e-]+)-([\d.e-]+) first-call losses (\d+)", line)
        if m:
            tool, step, w, n, lo, hi, fl = m.groups()
            rows[(tool, step)] = (f"{w}/{n}", float(lo), float(hi), int(fl))
    return rows


def _same(text, value):
    """Whether `value` equals the table's text up to its last printed digit (half a unit, rounding ties aside)."""
    unit = 10.0 ** -(len(text.split(".")[1]) if "." in text else 0)
    return abs(float(text) - value) <= 0.51 * unit + 1e-12 * abs(value)


def lint_table():
    problems = []
    rows = recount_rows()
    seen = set()
    for line in COMPARISON.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 5 or (cells[0].lower(), cells[1]) not in rows:
            continue
        key = (cells[0].lower(), cells[1])
        seen.add(key)
        wins, lo, hi, fl = rows[key]
        m = re.fullmatch(r"([\d.e-]+)-([\d.e-]+)", cells[3])
        ok = cells[2] == wins and m and cells[4] == str(fl)
        if ok:
            tlo, thi = float(m.group(1)), float(m.group(2))
            ok = _same(m.group(1), lo) and _same(m.group(2), hi)
        if not ok:
            problems.append(f"COMPARISON.md summary {key}: table says {cells[2:]}, recount says {wins}, {lo:.4g}-{hi:.4g}, {fl}")
    for key in sorted(set(rows) - seen):
        problems.append(f"COMPARISON.md summary has no row for {key}")
    return problems


def main():
    problems = lint_adapter()
    if "--skip-table" not in sys.argv:
        problems += lint_table()
    for p in problems:
        print("FAIL", p)
    print(f"fairness_lint: {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
