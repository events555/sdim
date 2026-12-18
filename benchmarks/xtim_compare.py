"""
Times sdim.magic against xtim at q = 2 on the same circuits.

The circuits are Stim text. sdim reads them with `sdim.stim_io.from_stim`, xtim with its own parser.
The cases are:

- `memory`: the rotated surface code memory of `stim.Circuit.generated("surface_code:rotated_memory_z")`
  at d = 3, 5, 7 and 2, 5 and 10 rounds, p = 1e-3 on every Clifford, reset, measurement and data
  qubit, with a T layer between rounds: `T` on every data qubit, `DEPOLARIZE1(p)` on them, `T_DAG` on
  them, at the start of each repeated round.
- `xtim`: the circuits of tests/testdata/xtim/qubit_laws.json, the `.stim` examples of xtim, and the
  circuits of xtim's examples/xdem that are not copies of those examples (`xdem ...`).
- `gates`: the CS and CCZ, CH, TPP, SPP and feedback (`CX rec[-1] 1`) circuits of
  tests/testdata/xtim/gate_laws.json, each tiled 10, 100 and 1000 times on disjoint qubits.

The steps, each timed on fresh objects so that no cache of either tool is reused:

- `parse`: sdim's `from_stim(text)`, xtim's `xtim.Circuit(text)`.
- `compile`: sdim's `sdim.magic.compile_sampler(circuit, dtype="auto")` on the parsed circuit, xtim's
  `xtim.compile_twirl_sampler(text, selfcheck=0)` (xtim's default `selfcheck=2000` also samples 2000
  shots to check the sampler; it is left out on both sides).
- `sample_1e5`, `sample_1e6`: `sampler.sample(shots)` (`SKIPPED` lists the cases that leave out a step). sdim returns one byte per detector and
  observable (dtype "auto" is uint8 at q = 2), xtim bit-packed bytes.
- `dem`: sdim's `str(sdim.magic.to_dem(circuit))`, xtim's
  `xtim.Circuit(text).detector_error_model_text(format="xdem")`: the exact extended model as text.

Each worker runs every step once to warm up (numba's on-disk cache, xtim's first allocations), then
times every step on fresh objects. The parent runs the sdim worker and the xtim worker alternately
(A B A B ...), `--repeats` times each, both pinned with `taskset` to the same core, and reports the
median of each step and the ratio sdim / xtim. A ratio above 1 means that sdim is slower. xtim runs in
its own environment: set `SDIM_XTIM_PYTHON` to its python (and `SDIM_XTIM_PATH` to a directory with
stim, as tests/_xtim.py reads them).

    SDIM_XTIM_PYTHON=/root/venv-xtim/bin/python SDIM_XTIM_PATH=/root/xtim-extra \\
        python benchmarks/xtim_compare.py --repeats 5 --core 3

The table goes to benchmarks/results/xtim_compare.md (`--out`). `--quick` runs one small case of each
kind with 2 repeats, as a smoke test.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
STEPS = ("parse", "compile", "sample_1e5", "sample_1e6", "dem")
SHOTS = {"sample_1e5": 100_000, "sample_1e6": 1_000_000}
XTIM_EXAMPLES = pathlib.Path(os.environ.get("XTIM_EXAMPLES", "/root/build-xtim/examples"))


# ------------------------------------------------------------------ the circuits (parent, sdim's environment)


def memory_text(d: int, rounds: int, p: float) -> str:
    """
    The rotated surface code memory, flattened, with a T, DEPOLARIZE1, T_DAG layer on the data qubits
    between consecutive rounds: right before the TICK that starts each round after the first.
    """
    import stim
    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=rounds,
                                     after_clifford_depolarization=p, before_round_data_depolarization=p,
                                     before_measure_flip_probability=p, after_reset_flip_probability=p)
    lines = str(circuit.flattened()).splitlines()
    data = " ".join([line for line in lines if line.startswith("M ")][-1].split()[1:])
    layer = [f"T {data}", f"DEPOLARIZE1({p}) {data}", f"T_DAG {data}"]
    ends = [i for i, line in enumerate(lines) if line.startswith("MR ")]
    out, inserted = [], 0
    for i, line in enumerate(lines):
        if line == "TICK" and any(end < i for end in ends) and inserted < sum(1 for end in ends if end < i):
            out += layer
            inserted += 1
        out.append(line)
    assert inserted == rounds - 1, (inserted, rounds)
    return "\n".join(out) + "\n"


def _shift_line(line: str, offset: int) -> str:
    """A Stim line with every qubit target moved by offset (records, arguments and products kept apart)."""
    import re
    name, _, rest = line.partition(" ")
    if not rest or name.startswith(("DETECTOR", "OBSERVABLE_INCLUDE")):
        return line
    if name.startswith(("TPP", "SPP")):
        return name + " " + re.sub(r"([XYZ])(\d+)", lambda m: f"{m.group(1)}{int(m.group(2)) + offset}", rest)
    return name + " " + " ".join(token if not token.isdigit() else str(int(token) + offset) for token in rest.split())


def tiled_text(text: str, copies: int, width: int) -> str:
    """copies of a circuit one after the other, copy i on qubits i * width ...; relative records stay valid."""
    lines = text.strip().splitlines()
    return "\n".join(_shift_line(line, i * width) for i in range(copies) for line in lines) + "\n"


# Steps that a case leaves out, by case name: at 1000 copies a run of xtim's 10^6 shots alone takes
# more than ten minutes, so both tools skip that step there.
# (name in gate_laws.json, number of qubits) of the circuits that the `gates` cases tile.
GATE_CASES = (("cs_ccz", 3), ("ch", 2), ("tpp", 3), ("spp", 2), ("feedback", 2))

SKIPPED = {f"{name} x1000": ("sample_1e6",) for name, _ in GATE_CASES}


def cases(quick: bool) -> list:
    """(kind, name, Stim text) of every case."""
    out = []
    memory = [(3, 2)] if quick else [(d, r) for d in (3, 5, 7) for r in (2, 5, 10)]
    for d, rounds in memory:
        out.append(("memory", f"surface d={d} rounds={rounds}", memory_text(d, rounds, 1e-3)))
    laws = json.loads((ROOT / "tests" / "testdata" / "xtim" / "qubit_laws.json").read_text("utf-8"))
    for entry in laws["circuits"][:1 if quick else None]:
        out.append(("xtim", entry["name"], entry["text"]))
    if not quick and XTIM_EXAMPLES.is_dir():
        bundled = sorted(XTIM_EXAMPLES.glob("*.stim"))
        for path in bundled:
            out.append(("xtim", f"example {path.stem}", path.read_text("utf-8")))
        # The circuits of xtim's examples/xdem that are not copies of the bundled examples.
        for path in sorted((XTIM_EXAMPLES / "xdem").glob("*.stim")):
            if path.stem not in {other.stem for other in bundled}:
                out.append(("xtim", f"xdem {path.stem}", path.read_text("utf-8")))
    gates = json.loads((ROOT / "tests" / "testdata" / "xtim" / "gate_laws.json").read_text("utf-8"))
    for name, width in GATE_CASES:
        text = gates["circuits"][name]["stim"]
        for copies in ((10,) if quick else (10, 100, 1000)):
            out.append(("gates", f"{name} x{copies}", tiled_text(text, copies, width)))
    return out


# ------------------------------------------------------------------ the workers (each in its own environment)


def _timed(function):
    start = time.perf_counter()
    value = function()
    return value, time.perf_counter() - start


def sdim_worker(text: str, nonce: int, skip: tuple = ()) -> dict:
    from sdim import magic
    from sdim.stim_io import from_stim
    times = {}
    for warm in (True, False):
        circuit, t = _timed(lambda: from_stim(text))
        times["parse"] = t
        sampler, t = _timed(lambda: magic.compile_sampler(circuit, seed=nonce, dtype="auto"))
        times["compile"] = t
        for step, shots in SHOTS.items():
            if step in skip:
                continue
            if warm and shots > 1000:
                sampler.sample(1000)
                continue
            _, times[step] = _timed(lambda: sampler.sample(shots))
        fresh = from_stim(text)
        _, times["dem"] = _timed(lambda: str(magic.to_dem(fresh)))
        if warm:
            cold = dict(times)
    return {"times": times, "cold": cold}


def xtim_worker(text: str, nonce: int, skip: tuple = ()) -> dict:
    import xtim
    times = {}
    for warm in (True, False):
        # A comment with a new number on each pass, so that no cache keyed by the text is reused.
        unique = f"{text}\n# {nonce} {warm}\n"
        _, times["parse"] = _timed(lambda: xtim.Circuit(unique))
        sampler, t = _timed(lambda: xtim.compile_twirl_sampler(unique + "# compile\n", selfcheck=0))
        times["compile"] = t
        for step, shots in SHOTS.items():
            if step in skip:
                continue
            if warm and shots > 1000:
                sampler.sample(1000, seed=nonce)
                continue
            _, times[step] = _timed(lambda: sampler.sample(shots, seed=nonce))
        _, times["dem"] = _timed(lambda: xtim.Circuit(unique + "# dem\n").detector_error_model_text(format="xdem"))
        if warm:
            cold = dict(times)
    return {"times": times, "cold": cold}


def worker_main(tool: str, path: str, nonce: int, skip: tuple) -> None:
    text = pathlib.Path(path).read_text("utf-8")
    try:
        result = (sdim_worker if tool == "sdim" else xtim_worker)(text, nonce, skip)
    except Exception as error:          # a refusal is a result: the table says which tool refused and why
        result = {"error": f"{type(error).__name__}: {str(error).splitlines()[0][:160]}"}
    sys.stdout.write(json.dumps(result))


# ------------------------------------------------------------------ the parent


def run(tool: str, path: str, nonce: int, core: int, timeout: float, skip: tuple = ()) -> dict:
    python = sys.executable if tool == "sdim" else os.environ.get("SDIM_XTIM_PYTHON")
    if not python:
        raise SystemExit("set SDIM_XTIM_PYTHON to xtim's python")
    env = dict(os.environ)
    if tool == "xtim" and os.environ.get("SDIM_XTIM_PATH"):
        env["PYTHONPATH"] = os.environ["SDIM_XTIM_PATH"]
    command = ["taskset", "-c", str(core), python, str(pathlib.Path(__file__).resolve()), "--worker", tool,
               "--case", path, "--nonce", str(nonce)] + (["--skip", *skip] if skip else [])
    try:
        done = subprocess.run(command, capture_output=True, text=True, env=env, timeout=timeout, check=False,
                              cwd=str(ROOT) if tool == "sdim" else None)
    except subprocess.TimeoutExpired:
        return {"error": f"timeout after {timeout:.0f} s"}
    if done.returncode != 0 or not done.stdout:
        return {"error": (done.stderr.strip().splitlines() or ["no output"])[-1][:160]}
    return json.loads(done.stdout)


def _fmt(seconds) -> str:
    if seconds is None:
        return "-"
    return f"{seconds * 1e3:.1f} ms" if seconds < 1 else f"{seconds:.2f} s"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--worker", choices=("sdim", "xtim"))
    parser.add_argument("--case")
    parser.add_argument("--nonce", type=int, default=0)
    parser.add_argument("--skip", nargs="*", default=())
    parser.add_argument("--only", nargs="*", default=None, help="run only the cases with these names")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--core", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", default=str(ROOT / "benchmarks" / "results" / "xtim_compare.md"))
    parser.add_argument("--json", default=None, help="also write the raw timings here")
    parser.add_argument("--from-json", default=None, help="only rebuild the table from the raw timings of a run")
    args = parser.parse_args()
    if args.worker:
        worker_main(args.worker, args.case, args.nonce, tuple(args.skip))
        return
    repeats = 2 if args.quick else args.repeats
    if args.from_json:
        # Rebuild the table from the raw timings of an earlier run.
        raw = json.loads(pathlib.Path(args.from_json).read_text("utf-8"))
        kinds = {name: kind for kind, name, _ in cases(False)} | {name: kind for kind, name, _ in cases(True)}
        rows = [(kinds.get(name, "xtim"), name, _medians(results)) for name, results in raw.items()]
        heads = {name: results.get("head") for name, results in raw.items()}
        write_table(rows, len(next(iter(raw.values()))["sdim"]), args, heads)
        return
    rows, raw, head = [], {}, _head()
    with tempfile.TemporaryDirectory() as folder:
        for index, (kind, name, text) in enumerate(cases(args.quick)):
            if args.only is not None and name not in args.only:
                continue
            path = os.path.join(folder, f"case{index}.stim")
            pathlib.Path(path).write_text(text, encoding="utf-8")
            results = {"sdim": [], "xtim": []}
            for repeat in range(repeats):
                for tool in ("sdim", "xtim"):               # A B A B ...
                    results[tool].append(run(tool, path, 1000 * index + repeat, args.core, args.timeout,
                                             SKIPPED.get(name, ())))
            raw[name] = dict(results, head=head)
            medians = _medians(results)
            rows.append((kind, name, medians))
            print(name, json.dumps(medians), flush=True)
            if args.json:
                pathlib.Path(args.json).write_text(json.dumps(raw, indent=1), encoding="utf-8")
    write_table(rows, repeats, args)


def _medians(results: dict) -> dict:
    """The median of each step over the runs of each tool, or the error of its first run when every run failed."""
    medians = {}
    for tool in ("sdim", "xtim"):
        good = [r for r in results[tool] if "times" in r]
        if not good:
            medians[tool] = results[tool][0].get("error", "failed")
            continue
        medians[tool] = {step: statistics.median(r["times"][step] for r in good) if step in good[0]["times"]
                         else None for step in STEPS}
        medians[tool]["cold_compile"] = statistics.median(r["cold"]["compile"] for r in good)
    return medians


# Where the time goes, from profiles of the steps where sdim is slower (cProfile on the Python side, and
# timings that take one part away at a time). Measured on the same machine as the table.
NOTES = """
## Where the time goes

Where sdim is slower:

1. `parse` (7 to 16 times xtim, 20 on one case). `sdim.stim_io.from_stim` is Python. It reads each
   Stim line and calls `Circuit.add_gate` once per gate instance: 8,896 calls for the d = 7, 10-round
   memory, about half of its time. xtim parses in C++. One `add_gate` call per Stim line with lists
   of targets would remove most of the calls.
2. `compile (cold)` (2 to 53 times on circuits up to 100 copies). The first `sdim.magic` call in a
   process imports numba and llvmlite and loads the cached kernels, about 150 ms. xtim's extension is
   compiled ahead of time.
3. `compile` on small circuits (1.8 to 3.3 times). A compile costs sdim about 1.3 to 1.5 ms of Python
   whatever the circuit (`xdem ccz_toy` 1.45 ms, `spp x10` 1.28 ms): `_Sweep.__init__` takes 25 to 35 %
   of it, and the rest is `_analyze` (`_build_chains`, `determinism`, `_gauge_shifts`,
   `_build_model`) with a few hundred small NumPy calls (`diff`, `cumsum`, `insert`). xtim compiles
   these circuits in about 0.5 ms. sdim compiles faster on every memory but d = 3 with 2 or 5 rounds
   and d = 5 with 2 rounds (0.44 to 0.86), on `cultivation_d5` and `color5_cultivation` (0.41 and
   0.42), on `cs_ccz x100` and `ch x100`, and on every circuit with 1000 copies of CS and CCZ, CH or
   TPP (0.01 to 0.81).
4. `sample` on small circuits with rotations (1.4 to 11 times: `xdem ccz_toy_obs_p5` 10.5,
   `cs_ccz x10` 8.7 to 11, `xdem ccz_toy` 4.8, `cultivation_d3_faithful` 4.1, `ch x10` 4,
   `tpp x10` 3.6, `xdem rm15rep` 3.3, `cultivation_d5` 2.8 to 4.1, the circuits of qubit_laws.json
   1.6 to 2.6, the memories with 2 rounds and d = 3 with 5 rounds 1.4 to 2.1).
   The rotations are what costs. With the CS, CCZ, T and T_DAG lines removed, sdim samples faster
   than xtim: per 10^5 shots, `cs_ccz x10` takes 1.6 ms in sdim and 2.6 ms in xtim,
   `xdem ccz_toy_obs_p5` 0.5 and 1.6 ms, `xdem rm15rep` 0.6 and 1.8 ms. The rotations add 76, 27 and
   8 ms to sdim and 3.3, 0.9 and 0.9 ms to xtim, 9 to 30 times more in sdim. That time is spent in
   the numba kernel `_sample_chunks_magic` and the rotation terms of the chain form (`_rotate_qubit`
   at q = 2). Since the per-component solve, the cost per shot is linear in the size of the circuit:
   on the tiled CS and CCZ circuit at 10, 30, 100, 300 and 1000 copies sdim takes 0.84, 1.98, 5.58,
   16.6 and 55.3 us per shot (it took 0.76, 2.05, 8.65, 37 and 382 us before).
5. `sample` on the Clifford circuits with 100 and 1000 copies of SPP or feedback (1.5 to 1.85).
   These models have no live axis and go through the native walk of `sdim.dem`. What remains is the
   output: sdim writes one byte per detector, xtim one bit. On `spp x1000` the walk takes 138 ms per
   10^5 shots writing bytes and 108 ms writing the bit-packed rows of `sdim.dem` (`bits` in
   `_draw_blocks`), against 103 ms for xtim. On `feedback x1000`, 122 and 79 ms against 86 ms. The
   200 MB of output at 1000 copies also costs its page faults.
6. `dem` (1.3 to 7.7 times, except at 1000 copies). Python string building in
   `MagicDetectorErrorModel._text` (one f-string per entry), one name per mechanism
   (`MagicModel.source`), and `_Sweep` making `CircuitInstruction` objects from the operation store.
   xtim writes the text in C++.

Where sdim is faster:

1. Sampling the larger memories (d = 5 with 10 rounds: 0.13 to 0.20, d = 7 with 10 rounds: 0.04 to
   0.06) and the circuits with 100 or 1000 copies of CS and CCZ, CH or TPP (0.04 to 0.49).
   `cs_ccz x1000` takes 5.5 s per 10^5 shots in sdim and 128 s in xtim. xtim's twirl sampler costs
   more per shot than linear in the size of the circuit: per shot on the tiled CS and CCZ circuit at
   10, 30, 100, 300 and 1000 copies, xtim takes 0.14, 1.6, 15.6, 119 and 1355 us (10^4 shots, one
   core), against sdim's 0.84 to 55.3 us above.
2. `sample_1e6` on `ch x100` and `tpp x100` (0.02 and 0.01). xtim's cost per shot grows with the
   number of shots one sampler has drawn on these circuits: on `ch x100`, successive calls of 10^5
   shots take 1.0, 3.4, 7.4 and 6.5 s, while the process grows by about 35 MB per call (the returned
   arrays are 2.5 MB). A fresh sampler is back at 1.0 s. `sample(10**6)` takes about 100 s there,
   against 10 times the 10^5 time on the other circuits. sdim's cost per shot does not change between
   calls.
3. `compile` and `dem` with 1000 copies of CS and CCZ or CH: xtim compiles `cs_ccz x1000` in 9.6 s and
   `ch x1000` in 6.9 s, sdim in 0.17 and 0.06 s.

`example cube_ccz` (0.01 and 0.00) is not a like-for-like case: the circuit has no detector and no
observable, so sdim returns empty rows without drawing. The two `code_switching` examples are refused
by both tools (their observable L0 is random without noise). `xdem code_switching_*_noobs` are the
same circuits without their observables, which both tools accept.
"""


def _head() -> str:
    """The short hash of the commit that sdim runs from."""
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True, check=False).stdout.strip()


def write_table(rows: list, repeats: int, args, heads: dict | None = None) -> None:
    import sdim
    head = _head()
    # The commits the cases were measured at, when the raw timings say so (a table rebuilt with --from-json
    # can hold cases from several runs).
    measured = {}
    for _, name, _ in rows:
        measured.setdefault((heads or {}).get(name) or head, []).append(name)
    order = sorted(measured, key=lambda commit: -len(measured[commit]))
    if order:
        head = order[0] + "".join(f", and {commit} for {', '.join(measured[commit])}" for commit in order[1:])
    native = "numba only (SDIM_NO_NATIVE)" if os.environ.get("SDIM_NO_NATIVE") else "native extension"
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo", encoding="utf-8")
                   if line.startswith("model name"))
    except (OSError, StopIteration):
        cpu = platform.processor()
    xtim_version = subprocess.run([os.environ["SDIM_XTIM_PYTHON"], "-c", "import xtim; print(xtim.__version__, "
                                   "xtim.ENGINE_VERSION)"], capture_output=True, text=True, check=False,
                                  env=dict(os.environ, PYTHONPATH=os.environ.get("SDIM_XTIM_PATH", ""))).stdout.strip()
    lines = ["# sdim.magic against xtim at q = 2", "",
             f"Made by `benchmarks/xtim_compare.py` with sdim {sdim.__version__} ({native}) and xtim {xtim_version}. "
             f"sdim ran at commit {head}. There were {repeats} runs of each tool, alternating, every run pinned to "
             f"core {args.core} with `taskset`, on "
             f"{cpu}. Each cell is the median of the warm runs. The ratio is sdim / xtim: above 1, sdim is slower. "
             "See the docstring of the script for what each step times. `compile (cold)` is the first compile in a "
             "fresh process, numba's on-disk cache and xtim's first allocations included.", ""]
    header = "| case | step | sdim | xtim | sdim / xtim |"
    for kind in ("memory", "xtim", "gates"):
        lines += [f"## {kind}", "", header, "|---|---|---|---|---|"]
        for row_kind, name, medians in rows:
            if row_kind != kind:
                continue
            a, b = medians["sdim"], medians["xtim"]
            if isinstance(a, str) or isinstance(b, str):
                # One tool refused the circuit: its message, and the other tool's times for reference.
                other = b if isinstance(a, str) else a
                for step in (STEPS if not isinstance(other, str) else ("all",)):
                    mine = a if isinstance(a, str) else _fmt(a[step])
                    theirs = b if isinstance(b, str) else _fmt(b[step])
                    lines.append(f"| {name} | {step} | {mine if step in ('parse', 'all') else '-'} | "
                                 f"{theirs if step in ('parse', 'all') or not isinstance(b, str) else '-'} | - |")
                continue
            for step in STEPS + ("cold_compile",):
                label = "compile (cold)" if step == "cold_compile" else step
                if a[step] is None or b[step] is None:
                    lines.append(f"| {name} | {label} | skipped | skipped | - |")
                    continue
                ratio = a[step] / b[step] if b[step] > 0 else float("inf")
                lines.append(f"| {name} | {label} | {_fmt(a[step])} | {_fmt(b[step])} | {ratio:.2f} |")
        lines.append("")
    path = pathlib.Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + NOTES, encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
