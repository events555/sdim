"""
Speed of sdim's samplers and shepherd's decoders on surface-code memory circuits.

For each (q, L) pair the script builds the circuit

    NoiseModel.circuit_level(q, 0.003, two_qudit="N2").apply(
        LogicalErrorRate(q, rounds="d").build(surface_code(L, q)))

and prints one table, with a column per pair and a row per measurement. The
rows are the functions registered with `@row`, in the order they are defined.
benchmarks/README.md says what each row measures and how to add one.

Run it from the repository root, with sdim and shepherd installed:

    python benchmarks/bench_sampling.py
    python benchmarks/bench_sampling.py --quick
    python benchmarks/bench_sampling.py --pairs 3,7 --threads 1 --rows dem_sampler

sdim, shepherd and numba are imported inside functions. numba reads
NUMBA_NUM_THREADS once, when it is imported, so `--threads` sets that variable
before anything imports numba.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Callable

NOISE = 0.003
DEFAULT_PAIRS = ((3, 7), (3, 11), (5, 11))


@dataclass(frozen=True)
class Settings:
    """
    Shot counts and repeats of one run.

    Attributes:
        sampler_shots (int): Shots per timed call of the DEM sampler.
        frame_shots (int): Frame shots of the larger timed call of the frame
            simulator. The smaller call has a fifth of them.
        decoder_shots (int): Shots each decoder decodes per timed call.
        repeats (int): Timed calls per measurement. A row reports the fastest.
    """
    sampler_shots: int
    frame_shots: int
    decoder_shots: int
    repeats: int


FULL = Settings(sampler_shots=200_000, frame_shots=5_000, decoder_shots=1_000, repeats=3)
QUICK = Settings(sampler_shots=20_000, frame_shots=1_000, decoder_shots=200, repeats=1)


class Skip(Exception):
    """
    Raised by a row that cannot be measured in this run.

    The table shows n/a in that cell and prints the message under the table.
    The run still exits with status 0.
    """


def build_circuit(q: int, L: int):
    """
    The benchmark circuit for dimension q and surface-code size L.

    Args:
        q (int): Qudit dimension.
        L (int): Side length of the surface code, also the number of rounds.

    Returns:
        sdim.Circuit: The noisy Z-basis memory circuit.
    """
    from shepherd.benchmarking.ler import LogicalErrorRate
    from shepherd.codes.css import surface_code
    from shepherd.noise_model import NoiseModel
    noiseless = LogicalErrorRate(q, rounds="d").build(surface_code(L, q))
    return NoiseModel.circuit_level(q, NOISE, two_qudit="N2").apply(noiseless)


def best_time(call: Callable[[], object], repeats: int) -> float:
    """
    The shortest wall time of `repeats` calls of `call`, in seconds.

    Args:
        call (callable): Function of no arguments to time.
        repeats (int): Number of calls, at least 1.

    Returns:
        float: Seconds taken by the fastest call.
    """
    best = math.inf
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        best = min(best, time.perf_counter() - start)
    return best


class Case:
    """
    One (q, L) pair of a run.

    Rows read the circuit and the values they share from here. Each value is
    built the first time a row asks for it and kept for the other rows of the
    same pair.

    Attributes:
        q (int): Qudit dimension.
        L (int): Surface-code size.
        settings (Settings): Shot counts and repeats.
    """

    def __init__(self, q: int, L: int, settings: Settings):
        self.q = q
        self.L = L
        self.settings = settings

    @cached_property
    def circuit(self):
        """The benchmark circuit, from `build_circuit`."""
        return build_circuit(self.q, self.L)

    @cached_property
    def dem(self):
        """The circuit's `DetectorErrorModel`."""
        from sdim.dem import DetectorErrorModel
        return DetectorErrorModel.from_circuit(self.circuit)

    @cached_property
    def decoder_detectors(self):
        """`settings.decoder_shots` rows of detector values from the DEM, drawn with seed 1."""
        detectors, _ = self.dem.sample(self.settings.decoder_shots, seed=1)
        return detectors

    @cached_property
    def frame_cost(self) -> tuple[float, float]:
        """
        Marginal and fixed cost of `Program.simulate(raw_detector_output=True)`.

        The simulator is timed at two frame-shot counts, n and n / 5, where n
        is `settings.frame_shots`. Each call builds the `Program` and runs
        `simulate(shots + 1)`, since the first shot is the reference shot and
        has no frame output. The marginal cost is the time difference over the
        shot difference, and the fixed cost is what remains of the smaller
        call. Both calls have the same fixed cost, building the `Program` and
        running the reference shot, so it cancels in the difference.

        Returns:
            tuple[float, float]: Seconds per frame shot, and seconds per call
                that do not depend on the shot count.

        Raises:
            Skip: If the shot counts are too small to tell the two costs apart.
        """
        from sdim import Program

        def run(shots: int) -> None:
            Program(self.circuit).simulate(shots=shots + 1, raw_detector_output=True)

        large = self.settings.frame_shots
        small = max(1, large // 5)
        if large <= small:
            raise Skip(f"--frame-shots {large} is too small, it needs at least 2 shots")
        run(min(small, 100))  # warm-up, which compiles or loads the numba kernels
        t_small = best_time(lambda: run(small), self.settings.repeats)
        t_large = best_time(lambda: run(large), self.settings.repeats)
        per_shot = (t_large - t_small) / (large - small)
        if per_shot <= 0:
            raise Skip(f"{large} frame shots took no longer than {small}, so the marginal cost is below "
                       f"the timing noise. Use a larger --frame-shots")
        return per_shot, t_small - small * per_shot


# ------------------------------------------------------------------ rows

@dataclass(frozen=True)
class Row:
    """
    One row of the table.

    Attributes:
        key (str): Short name, for `--rows`.
        label (str): Text in the table's first column.
        unit (str): Unit of the values. `format_value` formats "count",
            "s" and "shots/s" for reading and prints any other unit as a
            number with four significant digits.
        measure (callable): Takes a `Case` and returns the cell's value as a
            number. It raises `Skip` when the value cannot be measured in
            this run.
    """
    key: str
    label: str
    unit: str
    measure: Callable[[Case], float]


ROWS: list[Row] = []


def row(key: str, label: str, unit: str):
    """
    Registers the decorated function as a row, after the rows defined before it.

    Args:
        key (str): Short name for `--rows`, unique among the rows.
        label (str): Text in the table's first column.
        unit (str): Unit of the values (see `Row`).

    Returns:
        callable: A decorator that registers its function and returns it unchanged.

    Raises:
        ValueError: If a row with the same key exists.
    """
    def register(measure: Callable[[Case], float]) -> Callable[[Case], float]:
        if any(r.key == key for r in ROWS):
            raise ValueError(f"a row with key {key!r} is already registered")
        ROWS.append(Row(key, label, unit, measure))
        return measure
    return register


@row("detectors", "detectors", "count")
def detectors(case: Case) -> float:
    return case.dem.num_detectors


@row("mechanisms", "DEM mechanisms", "count")
def mechanisms(case: Case) -> float:
    return len(case.dem.mechanisms)


@row("dem_build_first", "DEM build, first call in a new process", "s")
def dem_build_first(case: Case) -> float:
    # A new Python process builds the circuit and times its first DetectorErrorModel.from_circuit.
    # The time includes loading the numba kernels from numba's cache, or compiling them when the
    # cache is empty. The child uses the same thread count as this process.
    from sdim.dem import _thread_count
    env = dict(os.environ, NUMBA_NUM_THREADS=str(_thread_count()))
    child = subprocess.run([sys.executable, os.path.abspath(__file__), "--first-build", f"{case.q},{case.L}"],
                           capture_output=True, text=True, env=env)
    if child.returncode != 0:
        raise RuntimeError(f"the child process failed with status {child.returncode}:\n{child.stderr.strip()}")
    return float(child.stdout.split()[-1])


@row("dem_build_warm", "DEM build, warm", "s")
def dem_build_warm(case: Case) -> float:
    from sdim.dem import DetectorErrorModel
    DetectorErrorModel.from_circuit(case.circuit)  # warm-up
    return best_time(lambda: DetectorErrorModel.from_circuit(case.circuit), case.settings.repeats)


@row("dem_sampler", "DEM sampler (compile_sampler, int64)", "shots/s")
def dem_sampler(case: Case) -> float:
    sampler = case.dem.compile_sampler(seed=1)
    sampler.sample(1024)  # warm-up
    shots = case.settings.sampler_shots
    return shots / best_time(lambda: sampler.sample(shots), case.settings.repeats)


@row("frame", "frame simulator, marginal (simulate)", "shots/s")
def frame(case: Case) -> float:
    per_shot, _ = case.frame_cost
    return 1 / per_shot


@row("frame_fixed", "frame simulator, fixed cost per call", "s")
def frame_fixed(case: Case) -> float:
    _, fixed = case.frame_cost
    if fixed < 0:
        raise Skip("the fixed cost of the frame simulator is below the timing noise. Use a larger --frame-shots")
    return fixed


def decoder_rate(case: Case, decoder) -> float:
    """
    Shots per second that `decoder` decodes on the case's detector samples.

    The decoder is compiled for the case's DEM outside the timing, and
    decodes the first 100 shots once before the timed calls.

    Args:
        case (Case): The (q, L) pair.
        decoder (shepherd.decoder.Decoder): The decoder, with its settings.

    Returns:
        float: Shots per second of the fastest timed call.
    """
    compiled = decoder.compile_decoder_for_dem(case.dem)
    shots = case.decoder_detectors
    compiled.decode_shots(shots[:100])  # warm-up
    return len(shots) / best_time(lambda: compiled.decode_shots(shots), case.settings.repeats)


@row("union_find", "union-find decoder", "shots/s")
def union_find(case: Case) -> float:
    from shepherd.decoders.union_find import QuditUnionFindDecoder
    return decoder_rate(case, QuditUnionFindDecoder())


@row("pymatching", "pymatching decoder", "shots/s")
def pymatching(case: Case) -> float:
    if importlib.util.find_spec("pymatching") is None:
        raise Skip('pymatching is not installed. Install it with: pip install -e "./shepherd[mwpm]"')
    from shepherd.decoders.pymatching_binarized_qudit_syndromes import MatchingDecoder
    return decoder_rate(case, MatchingDecoder())


# ------------------------------------------------------------------ output

def three_digits(value: float) -> str:
    """`value` with three significant digits, keeping trailing zeros (1.00, 14.0, 231, 0.0152)."""
    if value == 0 or not math.isfinite(value):
        return f"{value:g}"
    decimals = max(0, 2 - math.floor(math.log10(abs(value))))
    return f"{value:.{decimals}f}"


def format_value(value: float, unit: str) -> str:
    """
    A cell of the table.

    Args:
        value (float): The measured value.
        unit (str): Its unit. "count" prints an integer, "s" three significant
            digits, and "shots/s" three significant digits with a k or M
            suffix. Any other unit prints four significant digits.

    Returns:
        str: The formatted value.
    """
    if unit == "count":
        return f"{int(value):,}"
    if unit == "s":
        return three_digits(value)
    if unit == "shots/s":
        rounded = float(f"{value:.3g}")  # so that 999.6 prints as 1.00k, not 1000
        for factor, suffix in ((1e6, "M"), (1e3, "k")):
            if rounded >= factor:
                return three_digits(rounded / factor) + suffix
        return three_digits(rounded)
    return f"{value:.4g}"


def header_lines(settings: Settings) -> list[str]:
    """The lines above the table: versions, cores, numba threads, circuit and shot counts."""
    from importlib.metadata import version

    import numba
    import numpy
    from sdim.dem import _thread_count

    cores = os.cpu_count()
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else cores
    cores_text = f"{cores}" if available == cores else f"{cores} ({available} available to this process)"
    return [
        "sdim sampling benchmark",
        f"sdim {version('sdim')}, shepherd {version('shepherd')}, numba {numba.__version__}, "
        f"numpy {numpy.__version__}, Python {platform.python_version()}, {platform.system()} {platform.machine()}",
        f"cores {cores_text}, numba threads {_thread_count()}",
        f'circuit: surface_code(L, q), NoiseModel.circuit_level(q, {NOISE}, two_qudit="N2"), '
        f'LogicalErrorRate(q, rounds="d")',
        f"shots: DEM sampler {settings.sampler_shots}, frame simulator {max(1, settings.frame_shots // 5)} and "
        f"{settings.frame_shots}, decoders {settings.decoder_shots}. Each value is the best of "
        f"{settings.repeats} timed call{'s' if settings.repeats != 1 else ''}.",
    ]


def table_lines(rows: list[Row], pairs: list[tuple[int, int]], cells: dict[tuple[str, int], str]) -> list[str]:
    """The table, one line per row, with a column per (q, L) pair. cells[key, i] is the text of pair i."""
    head = ["row", "unit"] + [f"q={q} L={L}" for q, L in pairs]
    body = [[r.label, r.unit] + [cells[r.key, i] for i in range(len(pairs))] for r in rows]
    widths = [max(len(line[j]) for line in [head] + body) for j in range(len(head))]

    def line(cols: list[str]) -> str:
        text = [cols[0].ljust(widths[0]), cols[1].ljust(widths[1])]
        text += [col.rjust(w) for col, w in zip(cols[2:], widths[2:])]
        return "  ".join(text)

    return [line(head), "  ".join("-" * w for w in widths)] + [line(b) for b in body]


# ------------------------------------------------------------------ command line

def set_threads(threads: int | None) -> None:
    """
    Makes numba, and through it sdim, use `threads` threads.

    Before numba is imported this sets NUMBA_NUM_THREADS, which is what
    numba reads. After that it calls `numba.set_num_threads`, which accepts
    at most the count numba started with.

    Args:
        threads (int or None): Thread count. None leaves numba's default.

    Raises:
        SystemExit: If numba is already imported with fewer threads.
    """
    if threads is None:
        return
    if "numba" not in sys.modules:
        os.environ["NUMBA_NUM_THREADS"] = str(threads)
        return
    import numba
    if threads > numba.config.NUMBA_NUM_THREADS:
        raise SystemExit(f"--threads {threads}: numba was started with {numba.config.NUMBA_NUM_THREADS} threads "
                         f"and cannot use more")
    numba.set_num_threads(threads)


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def _pair(text: str) -> tuple[int, int]:
    try:
        q, L = (int(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a pair Q,L such as 3,7") from None
    if q < 2 or L < 2:
        raise argparse.ArgumentTypeError(f"{text!r}: Q and L must be at least 2")
    return q, L


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prints DEM build time and the speed of the DEM sampler, the frame simulator and the "
                    "decoders on surface-code memory circuits.")
    parser.add_argument("--pairs", nargs="+", type=_pair, metavar="Q,L",
                        help="(q, L) pairs, such as 3,7 5,11 (default: "
                             + " ".join(f"{q},{L}" for q, L in DEFAULT_PAIRS) + ")")
    parser.add_argument("--quick", action="store_true",
                        help=f"fewer shots and one timed call per value: DEM sampler {QUICK.sampler_shots}, "
                             f"frame simulator {QUICK.frame_shots}, decoders {QUICK.decoder_shots}. "
                             f"The options below override it")
    parser.add_argument("--sampler-shots", type=_positive_int,
                        help=f"shots per DEM sampler call (default {FULL.sampler_shots})")
    parser.add_argument("--frame-shots", type=_positive_int,
                        help=f"frame shots of the larger frame simulator call, the smaller has a fifth "
                             f"(default {FULL.frame_shots})")
    parser.add_argument("--decoder-shots", type=_positive_int,
                        help=f"shots per decoder call (default {FULL.decoder_shots})")
    parser.add_argument("--repeats", type=_positive_int,
                        help=f"timed calls per value, the fastest is reported (default {FULL.repeats})")
    parser.add_argument("--threads", type=_positive_int,
                        help="numba threads (default: numba's, which is NUMBA_NUM_THREADS or the core count)")
    parser.add_argument("--rows", nargs="+", metavar="KEY",
                        help="measure only these rows, by key (see --list-rows)")
    parser.add_argument("--list-rows", action="store_true", help="print the row keys and exit")
    # Used by the dem_build_first row: time the first DEM build of one pair in this process.
    parser.add_argument("--first-build", type=_pair, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.rows:
        unknown = [k for k in args.rows if k not in {r.key for r in ROWS}]
        if unknown:
            parser.error(f"unknown row key {', '.join(unknown)}. Known keys: {', '.join(r.key for r in ROWS)}")
    return args


def settings_from(args: argparse.Namespace) -> Settings:
    """The run's settings: `QUICK` or `FULL`, with the shot and repeat options given on the command line."""
    given = {name: getattr(args, name) for name in ("sampler_shots", "frame_shots", "decoder_shots", "repeats")
             if getattr(args, name) is not None}
    return replace(QUICK if args.quick else FULL, **given)


def first_build(q: int, L: int) -> None:
    """Prints the seconds that the first `DetectorErrorModel.from_circuit` call of this process takes."""
    circuit = build_circuit(q, L)
    from sdim.dem import DetectorErrorModel
    start = time.perf_counter()
    DetectorErrorModel.from_circuit(circuit)
    print(time.perf_counter() - start)


def main(argv: list[str] | None = None) -> int:
    """
    Runs the benchmark and prints the table.

    Args:
        argv (list of str, optional): Command-line arguments. sys.argv[1:] if None.

    Returns:
        int: 0, or 1 if a row raised an error other than `Skip`.
    """
    args = parse_args(argv)
    if args.list_rows:
        for r in ROWS:
            print(f"{r.key:<16} {r.unit:<8} {r.label}")
        return 0
    set_threads(args.threads)
    if args.first_build:
        first_build(*args.first_build)
        return 0

    settings = settings_from(args)
    rows = [r for r in ROWS if not args.rows or r.key in args.rows]
    pairs = list(args.pairs or DEFAULT_PAIRS)
    cells: dict[tuple[str, int], str] = {}
    notes: list[str] = []
    failed = False
    for i, (q, L) in enumerate(pairs):
        case = Case(q, L, settings)
        for r in rows:
            where = f"{r.label}, q={q} L={L}"
            start = time.perf_counter()
            try:
                cells[r.key, i] = format_value(r.measure(case), r.unit)
            except Skip as e:
                cells[r.key, i] = "n/a"
                notes.append(f"n/a in {where}: {e}")
            except Exception as e:
                failed = True
                cells[r.key, i] = "error"
                notes.append(f"error in {where}: {type(e).__name__}: {e}")
                traceback.print_exc()
            print(f"q={q} L={L} {r.key}: {cells[r.key, i]} ({time.perf_counter() - start:.1f} s)",
                  file=sys.stderr, flush=True)

    print("\n".join(header_lines(settings)))
    print()
    print("\n".join(table_lines(rows, pairs, cells)))
    if notes:
        print()
        print("\n".join(notes))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
