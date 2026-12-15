"""
Time and memory of sdim's DEM build, samplers and simulators, and of shepherd's decoders, on
surface-code memory circuits, as the code distance and the qudit dimension grow.

For a dimension q and a code size L the circuit is

    NoiseModel.circuit_level(q, 0.003, two_qudit="N2").apply(
        LogicalErrorRate(q, rounds="d").build(surface_code(L, q)))

The script runs two sweeps of (q, L) points by default:

    distance   q = 3, L = 5, 7, 11, 15, 21, 31
    dimension  L = 5, q = 3, 5, 17, 257, 65537, 1000003, 2147483629

For each sweep it prints a table of values with the fitted exponent of each row, a table of peak
memory and a table of shot counts. Each point runs in a new Python process that caps its address
space, and each row of a point is a stage with a time limit. A stage that times out, runs out of
memory or raises prints that in its cell, and the sweep goes on.

The rows are the functions registered with `@row`, in the order they are defined.
benchmarks/README.md says what each row measures and how to add one.

The decoder rows time `compile_decoder_for_dem` and `decode_shots`. They do not measure how
well a decoder corrects, so a fast row does not make a good decoder. Union-find is the decoder
for large q: its time per shot does not grow with q, and at L = 5 and q = 65537 to 2147483629
it leaves under 10 logical errors in 40,000 shots, where not decoding leaves about 6,000. The
binarized "pymatching" decoder also runs at every q, but at large q it is worse than not
decoding from distance 7 on. The docstrings of shepherd's union_find.py and
pymatching_binarized_qudit_syndromes.py hold the measured rates. "pymatching_keppens" has one
matching node per detector and non-zero value, so its graph grows with q. Its caps refuse such
a graph with a ValueError that names the decoders to use instead, and its cell reads "refused".

The rows union_find_above and union_find_above_fill decode the same circuit at p = 0.05, above
the threshold, where one cluster spans most of the model and goes through union-find's sparse
elimination. Their time per shot grows as L**4.4 and reaches about 1.2 s at L = 31, so they run
only with `--above-threshold`.

Run it from the repository root, with sdim and shepherd installed:

    python benchmarks/bench_sampling.py
    python benchmarks/bench_sampling.py --quick
    python benchmarks/bench_sampling.py --sweeps distance --distances 5 7 11 --rows dem_sampler frame
    python benchmarks/bench_sampling.py --sweeps distance --above-threshold --rows union_find_above

The parent process never imports sdim, shepherd or numba. Each point's process reads
NUMBA_NUM_THREADS when it imports numba, and `--threads` sets that variable for it.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import queue
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass, replace
from typing import Callable

NOISE = 0.003
# Default noise of the above-threshold rows, well above the surface code's threshold.
ABOVE_NOISE = 0.05
# Shots that the sparse-fill row decodes. The fill is the largest over them.
FILL_SHOTS = 8
# Canonical names of the gates that add a measurement record to each shot of Program.simulate.
MEASUREMENT_GATES = frozenset({"M", "M_X", "RESET"})
# Bytes that Program.simulate keeps per measurement record per frame shot: one MeasurementResult
# and its list entry, measured at about 125 on CPython 3.13. Sizes the frame simulator's shots.
FRAME_BYTES_PER_RECORD = 150
# Prefix of the result lines that a point's process writes to stdout.
MESSAGE = "@@bench "
# Seconds the parent waits for a point's process to import its modules and write its first line,
# and between the end of one stage and the start of the next.
STARTUP_SECONDS = 120


# ------------------------------------------------------------------ sweeps and settings

@dataclass(frozen=True)
class Sweep:
    """
    A list of (q, L) points measured and printed together.

    Attributes:
        name (str): Name for `--sweeps`.
        title (str): Title of the sweep's tables.
        variable (str): "L" or "q", the variable each row's exponent is fitted
            against, or "" for no fit.
        points (tuple of (int, int)): The (q, L) pairs, one column each.
    """
    name: str
    title: str
    variable: str
    points: tuple[tuple[int, int], ...]

    def column(self, q: int, L: int) -> str:
        """The column heading of the point (q, L)."""
        return {"L": f"L={L}", "q": f"q={q}"}.get(self.variable, f"q={q} L={L}")


DISTANCES = (5, 7, 11, 15, 21, 31)
QUICK_DISTANCES = (5, 7, 11)
DIMENSIONS = (3, 5, 17, 257, 65537, 1000003, 2147483629)


def distance_sweep(q: int, distances: tuple[int, ...]) -> Sweep:
    """The sweep over the code size L at dimension q."""
    return Sweep("distance", f"distance sweep, q = {q}, L = {', '.join(map(str, distances))}", "L",
                 tuple((q, L) for L in distances))


def dimension_sweep(L: int, dimensions: tuple[int, ...]) -> Sweep:
    """The sweep over the dimension q at code size L."""
    return Sweep("dimension", f"dimension sweep, L = {L}, q = {', '.join(map(str, dimensions))}", "q",
                 tuple((q, L) for q in dimensions))


def _default_memory_limit_gb() -> float:
    """Half of the machine's physical memory, at most 8 GB, or 8 GB if it cannot be read."""
    try:
        physical = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except (AttributeError, ValueError, OSError):
        return 8.0
    return round(min(8.0, physical / 2), 1)


@dataclass(frozen=True)
class Settings:
    """
    How each stage is measured.

    Attributes:
        target (float): Seconds that one timed call should take. Rows that
            measure a cost per shot grow their shot count until a call takes
            this long, or until the shot count reaches its cap.
        repeats (int): Most timed calls per value. The value is the fastest.
            Calls stop once they have taken repeats * target seconds in all,
            after at least two unless one call alone took that long.
        max_shots (int): Cap on the shots of one timed call.
        budget_mb (float): Cap on the output of one timed call, in MB. A
            row turns it into a shot cap from the bytes it keeps per shot.
        time_limit (float): Seconds a stage may take before it is stopped.
        memory_limit_gb (float): Address-space cap (RLIMIT_AS) of each
            point's process, in GB. 0 sets no cap.
        above_noise (float): Noise p of the circuit that the above-threshold
            rows decode.
    """
    target: float
    repeats: int
    max_shots: int
    budget_mb: float
    time_limit: float
    memory_limit_gb: float
    above_noise: float = ABOVE_NOISE


FULL = Settings(target=0.5, repeats=3, max_shots=100_000, budget_mb=256, time_limit=60,
                memory_limit_gb=_default_memory_limit_gb())
QUICK = replace(FULL, target=0.05, budget_mb=64, time_limit=5)


# ------------------------------------------------------------------ measuring

class Skip(Exception):
    """Raised by a row that has nothing to measure in this run. The cell shows n/a and the message."""


class Blocked(Exception):
    """
    Raised by a row that needs a value whose stage failed earlier in the same point.

    Args:
        name (str): The value that failed, such as "circuit construction".
        reason (str): How it failed, such as "timeout after 60 s".
    """

    def __init__(self, name: str, reason: str):
        super().__init__(f"needs {name}, which failed in an earlier stage ({reason})")
        self.name = name
        self.reason = reason


@dataclass(frozen=True)
class Measured:
    """
    A row's value, and the shots of each timed call when the row has shots.

    Attributes:
        value (float): The value, in the row's unit.
        shots (int or None): Shots per timed call.
    """
    value: float
    shots: int | None = None


def build_circuit(q: int, L: int, noise: float = NOISE):
    """
    The benchmark circuit for dimension q and code size L.

    Args:
        q (int): Qudit dimension.
        L (int): Side length of the surface code, also the number of rounds.
        noise (float): The circuit-level noise p.

    Returns:
        sdim.Circuit: The noisy Z-basis memory circuit.
    """
    from shepherd.benchmarking.ler import LogicalErrorRate
    from shepherd.codes.css import surface_code
    from shepherd.noise_model import NoiseModel
    noiseless = LogicalErrorRate(q, rounds="d").build(surface_code(L, q))
    return NoiseModel.circuit_level(q, noise, two_qudit="N2").apply(noiseless)


def elapsed(call: Callable, *args) -> float:
    """
    Seconds that call(*args) takes.

    A garbage collection runs first, outside the timing, so a collection
    that the previous call left due does not land in this one. `run_stage`
    freezes the objects that exist when a stage starts, so this collection
    and those during the call scan only the objects the stage creates.
    """
    gc.collect()
    start = time.perf_counter()
    call(*args)
    return time.perf_counter() - start


def best_time(call: Callable[[], object], settings: Settings) -> float:
    """
    The fastest of up to `settings.repeats` timed calls of `call`, in seconds.

    The calls stop once they have taken repeats * target seconds in all.
    A call that alone takes longer than that runs once. Otherwise at least
    two calls run when repeats allows two, so one slow outlier does not
    decide the value.

    Args:
        call (callable): Function of no arguments.
        settings (Settings): The run's settings.

    Returns:
        float: Seconds of the fastest call.
    """
    best, spent = math.inf, 0.0
    for calls in range(1, settings.repeats + 1):
        t = elapsed(call)
        best, spent = min(best, t), spent + t
        budget = settings.repeats * settings.target
        if spent >= budget and (calls >= 2 or t >= budget):
            break
    return best


def shots_in_budget(settings: Settings, bytes_per_shot: float) -> int:
    """
    The most shots whose output fits `settings.budget_mb`.

    Args:
        settings (Settings): The run's settings.
        bytes_per_shot (float): Output bytes that one shot keeps.

    Returns:
        int: A shot count between 1 and `settings.max_shots`.
    """
    fit = int(settings.budget_mb * 2 ** 20 // max(1.0, bytes_per_shot))
    return max(1, min(settings.max_shots, fit))


def _grow(shots: int, seconds: float, target: float, cap: int) -> int:
    """The next shot count after `shots` shots took `seconds`: aimed 10% past the target, 2x to 16x larger."""
    want = 16 * shots if seconds <= 0 else math.ceil(1.1 * shots * target / seconds)
    return min(cap, max(2 * shots, min(16 * shots, want)))


def time_per_shot(run: Callable[[int], object], cap: int, settings: Settings) -> Measured:
    """
    Microseconds per shot of `run(shots)`, at a shot count whose call takes about the target time.

    The first call, with min(8, cap) shots, is a warm-up that compiles or
    loads numba kernels. The shot count then grows until a call takes
    `settings.target` seconds or the count reaches `cap`. The last of these
    calls has the final count and is discarded as the full-size warm-up.
    The value comes from `best_time` at that count.

    Args:
        run (callable): Takes a shot count and runs that many shots.
        cap (int): Most shots per call.
        settings (Settings): The run's settings.

    Returns:
        Measured: Microseconds per shot, and the shots of each timed call.
    """
    shots = min(8, cap)
    run(shots)
    seconds = elapsed(run, shots)
    while shots < cap and seconds < settings.target:
        shots = _grow(shots, seconds, settings.target, cap)
        seconds = elapsed(run, shots)
    return Measured(best_time(lambda: run(shots), settings) / shots * 1e6, shots)


def describe(error: BaseException) -> str:
    """A one-line description of a stage's exception, for the notes under the tables."""
    if isinstance(error, (Skip, Blocked)):
        return str(error)
    text = str(error).strip().splitlines()
    text = f"{type(error).__name__}: {text[0]}" if text else type(error).__name__
    return text if len(text) <= 200 else text[:197] + "..."


def status_of(error: BaseException) -> str:
    """The cell text of a stage that raised `error`."""
    if isinstance(error, Skip):
        return "n/a"
    if isinstance(error, Blocked):
        return "blocked"
    if isinstance(error, MemoryError):
        return "MemoryError"
    if isinstance(error, (ValueError, NotImplementedError)):
        return "refused"
    return "error"


class Case:
    """
    One (q, L) point, inside the process that measures it.

    Rows read the circuit and the values they share from here. Each value is
    built the first time a row asks for it and kept for the later rows. A
    value whose build failed stays failed, and later rows that ask for it
    raise `Blocked` at once.

    Args:
        q (int): Qudit dimension.
        L (int): Code size.
        settings (Settings): The run's settings.
        failures (dict, optional): Values that failed in an earlier process
            of the same point, as name -> (name of the value that failed
            first, how it failed). Rows that need them are blocked.
        events (callable, optional): Called as events("building", name)
            before a value is built and events("built", name) after, so that
            the parent knows which values a stage it stops was building.

    Attributes:
        q (int): Qudit dimension.
        L (int): Code size.
        settings (Settings): The run's settings.
    """

    def __init__(self, q: int, L: int, settings: Settings, failures: dict | None = None,
                 events: Callable[[str, str], None] | None = None):
        self.q = q
        self.L = L
        self.settings = settings
        self._values: dict[str, object] = {}
        self._failures: dict[str, tuple[str, str]] = {name: tuple(f) for name, f in (failures or {}).items()}
        self._events = events

    def shared(self, name: str, build: Callable[[], object]):
        """
        The value called `name`, from `build()` on the first call.

        Args:
            name (str): Name of the value, used in the messages of the rows
                that it blocks.
            build (callable): Function of no arguments that builds the value.

        Returns:
            The value.

        Raises:
            Blocked: If building the value failed in an earlier call, or failed
                because a value it needs failed.
        """
        if name in self._failures:
            raise Blocked(*self._failures[name])
        if name not in self._values:
            if self._events:
                self._events("building", name)
            try:
                self._values[name] = build()
            except Blocked as e:
                self._failures[name] = (e.name, e.reason)
                raise
            except BaseException as e:
                self._failures[name] = (name, describe(e))
                raise
            finally:
                if self._events:
                    self._events("built", name)
        return self._values[name]

    def release(self, name: str) -> None:
        """
        Drops the value `name` if it was built, so that its memory does not count in the peak RSS
        of later stages. A later `shared(name, build)` builds it again. A failure stays recorded.
        """
        self._values.pop(name, None)

    def check(self, name: str) -> None:
        """
        Raises `Blocked` if the value `name` failed earlier. Does not build it.

        A row that would repeat a failed step, such as a decoder that calls
        `dem.to_lines()` after the to_lines row failed, calls this first.
        """
        if name in self._failures:
            raise Blocked(*self._failures[name])

    def _timed(self, name: str, build: Callable[[], object]) -> tuple[object, float]:
        def timed_build():
            start = time.perf_counter()
            value = build()
            return value, time.perf_counter() - start
        return self.shared(name, timed_build)

    @property
    def circuit(self):
        """The benchmark circuit, from `build_circuit`."""
        return self._timed("circuit construction", lambda: build_circuit(self.q, self.L))[0]

    @property
    def circuit_seconds(self) -> float:
        """Seconds that building the circuit took."""
        return self._timed("circuit construction", lambda: build_circuit(self.q, self.L))[1]

    @property
    def small_circuit(self):
        """The L = 3 circuit at the same q, for warm-up calls that load the same numba kernels cheaply."""
        return self.shared("L = 3 circuit", lambda: build_circuit(self.q, 3))

    @property
    def dem(self):
        """The circuit's `DetectorErrorModel`."""
        return self._timed("DEM build", self._build_dem)[0]

    @property
    def dem_seconds(self) -> float:
        """Seconds of the first `DetectorErrorModel.from_circuit` call of this process."""
        return self._timed("DEM build", self._build_dem)[1]

    def _build_dem(self):
        from sdim.dem import DetectorErrorModel
        return DetectorErrorModel.from_circuit(self.circuit)

    @property
    def records_per_shot(self) -> int:
        """Measurement records per shot: the circuit's M, M_X and RESET gates."""
        return sum(1 for op in self.circuit.operations if op.name in MEASUREMENT_GATES)

    @property
    def detector_gates(self) -> int:
        """Detectors and observables of the circuit: its DETECTOR and LOGICAL_OBSERVABLE gates."""
        return sum(1 for op in self.circuit.operations if op.name in ("DETECTOR", "LOGICAL_OBSERVABLE"))

    @property
    def decoder_detectors(self):
        """Detector samples for the decoder rows: as many as the budget allows, drawn from the DEM with seed 1."""
        def draw():
            shots = shots_in_budget(self.settings, 8 * self.dem.num_detectors)
            return self.dem.sample(shots, seed=1)[0]
        return self.shared("decoder samples", draw)

    @property
    def small_dem(self):
        """The DEM of the L = 3 circuit, for warm-up calls of the decoders' compile step."""
        def build():
            from sdim.dem import DetectorErrorModel
            return DetectorErrorModel.from_circuit(self.small_circuit)
        return self.shared("L = 3 DEM", build)

    @property
    def above_dem(self):
        """The DEM of the circuit at noise `settings.above_noise`, above the threshold."""
        def build():
            from sdim.dem import DetectorErrorModel
            return DetectorErrorModel.from_circuit(build_circuit(self.q, self.L, self.settings.above_noise))
        return self.shared("DEM above threshold", build)

    @property
    def above_detectors(self):
        """Detector samples of `above_dem`, as many as the budget allows, drawn with seed 1."""
        def draw():
            shots = shots_in_budget(self.settings, 8 * self.above_dem.num_detectors)
            return self.above_dem.sample(shots, seed=1)[0]
        return self.shared("decoder samples above threshold", draw)


# ------------------------------------------------------------------ rows

@dataclass(frozen=True)
class Row:
    """
    One row of the tables.

    Attributes:
        key (str): Short name, for `--rows`.
        label (str): Text in the tables' first column.
        unit (str): Unit of the values. `format_value` formats "count", "s"
            and "us/shot" for reading and prints any other unit as a number
            with four significant digits.
        measure (callable): Takes a `Case` and returns the value as a number
            or a `Measured`. It raises `Skip` when there is nothing to
            measure in this run.
        option (str or None): The command-line option that adds the row to
            a run, such as "--above-threshold", for a row too slow for the
            default run. None for a row that runs by default. `--rows` runs
            any row.
        needs (tuple of str): Keys of rows that build a value this row needs.
            A run that has this row runs those rows too, before it, so that a
            failure of the value reads as that row's failure and this row's
            cell reads "blocked", whichever rows `--rows` names.
    """
    key: str
    label: str
    unit: str
    measure: Callable[[Case], "float | Measured"]
    option: str | None = None
    needs: tuple[str, ...] = ()


ROWS: list[Row] = []


def row(key: str, label: str, unit: str, option: str | None = None, needs: tuple[str, ...] = ()):
    """
    Registers the decorated function as a row, after the rows defined before it.

    Args:
        key (str): Short name for `--rows`, unique among the rows.
        label (str): Text in the tables' first column.
        unit (str): Unit of the values (see `Row`).
        option (str, optional): The command-line option that adds the row to
            a run (see `Row`). None for a row that runs by default.
        needs (tuple of str, optional): Keys of rows that build a value this
            row needs (see `Row`). They must be registered before this row.

    Returns:
        callable: A decorator that registers its function and returns it unchanged.

    Raises:
        ValueError: If a row with the same key exists.
    """
    def register(measure: Callable[[Case], "float | Measured"]):
        if any(r.key == key for r in ROWS):
            raise ValueError(f"a row with key {key!r} is already registered")
        missing = [k for k in needs if not any(r.key == k for r in ROWS)]
        if missing:
            raise ValueError(f"row {key!r} needs rows that are not registered before it: {missing}")
        ROWS.append(Row(key, label, unit, measure, option, tuple(needs)))
        return measure
    return register


@row("circuit", "circuit construction (shepherd)", "s")
def circuit(case: Case) -> float:
    return case.circuit_seconds


@row("operations", "circuit operations", "count")
def operations(case: Case) -> float:
    return len(case.circuit.operations)


@row("dem_build_first", "DEM build, first call in the process", "s")
def dem_build_first(case: Case) -> float:
    # Each point runs in a new process, so this includes loading sdim's numba kernels from numba's
    # cache, or compiling them when the cache is empty.
    return case.dem_seconds


@row("detectors", "detectors", "count")
def detectors(case: Case) -> float:
    return case.dem.num_detectors


@row("mechanisms", "DEM mechanisms", "count")
def mechanisms(case: Case) -> float:
    return len(case.dem.mechanisms)


@row("dem_build_warm", "DEM build, warm", "s")
def dem_build_warm(case: Case) -> float:
    from sdim.dem import DetectorErrorModel
    case.dem  # the first build is the warm-up
    return best_time(lambda: DetectorErrorModel.from_circuit(case.circuit), case.settings)


@row("dem_sampler", "DEM sampler, compile_sampler (int64)", "us/shot")
def dem_sampler(case: Case) -> Measured:
    sampler = case.dem.compile_sampler(seed=1)
    width = case.dem.num_detectors + case.dem.num_observables
    return time_per_shot(sampler.sample, shots_in_budget(case.settings, 8 * width), case.settings)


@row("dem_sampler_auto", 'DEM sampler, compile_sampler (dtype="auto")', "us/shot")
def dem_sampler_auto(case: Case) -> Measured:
    # The narrowest of uint8, uint16 and uint32 that holds d - 1, so the budget holds more shots.
    sampler = case.dem.compile_sampler(seed=1, dtype="auto")
    width = case.dem.num_detectors + case.dem.num_observables
    cap = shots_in_budget(case.settings, sampler.dtype.itemsize * width)
    return time_per_shot(sampler.sample, cap, case.settings)


@row("dem_sampler_postselect", 'DEM sampler, every detector post-selected (dtype="auto")', "us/shot")
def dem_sampler_postselect(case: Case) -> Measured:
    # Time per attempted shot of sample(shots, postselect=all detectors). A shot is dropped at its
    # first non-zero detector, so this reads at most the plain rows once more.
    import numpy as np
    sampler = case.dem.compile_sampler(seed=1, dtype="auto")
    mask = np.ones(case.dem.num_detectors, dtype=bool)
    width = case.dem.num_detectors + case.dem.num_observables
    cap = shots_in_budget(case.settings, sampler.dtype.itemsize * width)
    return time_per_shot(lambda shots: sampler.sample(shots, postselect=mask), cap, case.settings)


def sparse_bytes_per_shot(case: Case) -> float:
    """Output bytes per shot of `sample_sparse` (dtype="auto"): CSR rows and dense observables, from 1024 shots."""
    if "sparse_bytes" not in case.__dict__:
        sparse, obs = case.dem.compile_sampler(seed=1, dtype="auto").sample_sparse(1024)
        case.__dict__["sparse_bytes"] = (sum(array.nbytes for array in sparse) + obs.nbytes) / 1024
    return case.__dict__["sparse_bytes"]


@row("dem_sparse", 'DEM sampler, sample_sparse (dtype="auto")', "us/shot")
def dem_sparse(case: Case) -> Measured:
    # The non-zero detectors of each shot in CSR form. A shot costs its fired mechanisms and a sort
    # of the detectors they touched, not the number of detectors.
    sampler = case.dem.compile_sampler(seed=1, dtype="auto")
    cap = shots_in_budget(case.settings, sparse_bytes_per_shot(case))
    return time_per_shot(sampler.sample_sparse, cap, case.settings)


@row("dem_sparse_postselect", 'DEM sampler, sample_sparse, every detector post-selected (dtype="auto")', "us/shot")
def dem_sparse_postselect(case: Case) -> Measured:
    # Time per attempted shot. A shot is dropped at its first listed detector.
    import numpy as np
    sampler = case.dem.compile_sampler(seed=1, dtype="auto")
    mask = np.ones(case.dem.num_detectors, dtype=bool)
    cap = shots_in_budget(case.settings, sparse_bytes_per_shot(case))
    return time_per_shot(lambda shots: sampler.sample_sparse(shots, postselect=mask), cap, case.settings)


@row("dense_bytes", "DEM sampler output, dense int64, bytes per shot", "bytes/shot")
def dense_bytes(case: Case) -> float:
    return 8.0 * (case.dem.num_detectors + case.dem.num_observables)


@row("dense_auto_bytes", 'DEM sampler output, dense dtype="auto", bytes per shot', "bytes/shot")
def dense_auto_bytes(case: Case) -> float:
    import numpy as np
    from sdim.dem import _sample_dtype
    itemsize = np.dtype(_sample_dtype("auto", case.dem.dimension)).itemsize
    return float(itemsize * (case.dem.num_detectors + case.dem.num_observables))


@row("sparse_bytes", 'DEM sampler output, sample_sparse (dtype="auto"), bytes per shot', "bytes/shot")
def sparse_bytes(case: Case) -> float:
    return sparse_bytes_per_shot(case)


def fired_batch(case: Case) -> tuple:
    """One batch of at most 1024 shots with its fired lists, for the rows that size or replay them."""
    if "fired_batch" not in case.__dict__:
        width = case.dem.num_detectors + case.dem.num_observables
        shots = min(1024, shots_in_budget(case.settings, 16 * width))
        case.__dict__["fired_batch"] = (shots, case.dem.compile_sampler(seed=1).sample(shots, return_fired=True))
    return case.__dict__["fired_batch"]


@row("dem_sampler_fired", "DEM sampler with fired lists, sample(return_fired=True) (int64)", "us/shot")
def dem_sampler_fired(case: Case) -> Measured:
    sampler = case.dem.compile_sampler(seed=1)
    width = case.dem.num_detectors + case.dem.num_observables
    return time_per_shot(lambda shots: sampler.sample(shots, return_fired=True),
                         shots_in_budget(case.settings, 8 * width), case.settings)


@row("fired_per_shot", "fired mechanisms per shot", "per shot")
def fired_per_shot(case: Case) -> float:
    shots, (_, _, fired) = fired_batch(case)
    return len(fired.mechanism_index) / shots


@row("fired_bytes", "fired lists, bytes per shot", "bytes/shot")
def fired_bytes(case: Case) -> float:
    shots, (_, _, fired) = fired_batch(case)
    return sum(array.nbytes for array in fired) / shots


@row("fired_replay", "replay of fired lists, dem.apply_fired", "us/shot")
def fired_replay(case: Case) -> float:
    # One call reads the model once and then adds the listed mechanisms, so this includes the pass
    # over the model, spread over the shots of the batch.
    shots, (_, _, fired) = fired_batch(case)
    case.dem.apply_fired(fired)
    return best_time(lambda: case.dem.apply_fired(fired), case.settings) / shots * 1e6


def table_circuit(circuit):
    """
    The benchmark circuit with every noise gate replaced by a general Pauli channel.

    An N1 gate of probability p becomes `pauli_probs` with p split over X, X**-1, Z and X Z**-1
    (X, Z and XZ at q = 2), and an N2 gate becomes six two-qudit Paulis. The tables list the same
    number of rows at every q, and all gates of one kind share one table.

    Args:
        circuit (sdim.Circuit): The circuit of `build_circuit`.

    Returns:
        sdim.Circuit: The same gates with table noise.
    """
    from sdim import Circuit
    d = circuit.dimension
    m = d - 1
    one = {(1, 0): 0.3, (m, 0): 0.2, (0, 1): 0.4, (1, m): 0.1} if d > 2 else {(1, 0): 0.5, (0, 1): 0.4, (1, 1): 0.1}
    two = {(1, 0, 0, 0): 0.2, (0, 1, 0, m): 0.2, (m, 0, 1, 0): 0.2, (0, 0, 0, 1): 0.2, (1, 1, 1, 1): 0.1}
    two[(0, 0, 1, m) if d > 2 else (0, 0, 1, 0)] = 0.1
    tables: dict = {}
    out = Circuit(circuit.num_qudits, d)
    for op in circuit.operations:
        params = op.params or {}
        if op.name in ("N1", "N2"):
            shape = one if op.name == "N1" else two
            key = (op.name, params["prob"])
            if key not in tables:
                tables[key] = {k: w * params["prob"] for k, w in shape.items()}
            params = {"pauli_probs": tables[key]}
        if op.target_index is None:
            out.add_gate(op.name, op.qudit_index, **params)
        else:
            out.add_gate(op.name, op.qudit_index, op.target_index, **params)
    return out


def table_dem(case: Case):
    """The DEM of `table_circuit(case.circuit)`, built once per point."""
    from sdim.dem import DetectorErrorModel
    return case.shared("table_dem", lambda: DetectorErrorModel.from_circuit(table_circuit(case.circuit)))


@row("table_mechanisms", "table DEM mechanisms (pauli_probs on every noise gate)", "count")
def table_mechanisms(case: Case) -> float:
    return sum(m.table is not None for m in table_dem(case).mechanisms)


@row("table_compile", "table DEM, compile_sampler", "s")
def table_compile(case: Case) -> float:
    dem = table_dem(case)
    return best_time(lambda: dem.compile_sampler(seed=1), case.settings)


@row("table_sampler", "table DEM sampler, compile_sampler (int64)", "us/shot")
def table_sampler(case: Case) -> Measured:
    dem = table_dem(case)
    sampler = dem.compile_sampler(seed=1)
    width = dem.num_detectors + dem.num_observables
    return time_per_shot(sampler.sample, shots_in_budget(case.settings, 8 * width), case.settings)


@row("table_sampler_auto", 'table DEM sampler, compile_sampler (dtype="auto")', "us/shot")
def table_sampler_auto(case: Case) -> Measured:
    dem = table_dem(case)
    sampler = dem.compile_sampler(seed=1, dtype="auto")
    width = dem.num_detectors + dem.num_observables
    return time_per_shot(sampler.sample, shots_in_budget(case.settings, sampler.dtype.itemsize * width), case.settings)


@row("tableau_shot", "tableau shot, simulate(shots=1)", "s")
def tableau_shot(case: Case) -> float:
    from sdim import Program
    Program(case.small_circuit).simulate(shots=1)  # warm-up
    return case.shared("tableau shot",
                       lambda: best_time(lambda: Program(case.circuit).simulate(shots=1), case.settings))


def marginal_cost(run: Callable[[int], object], cap: int, settings: Settings) -> Measured:
    """
    Microseconds per shot of `run(shots)`, apart from a fixed cost per call.

    The frame simulator's calls run one tableau reference shot and then the
    frame shots, so their time is a fixed cost plus a cost per shot. The cost
    per shot is the time difference of two calls over their shot difference.
    The shot count grows until the shots of a call take the target time and
    as long as the fixed cost of a call, whose jitter would otherwise swamp
    the difference, or until `cap` stops it. When the fixed cost alone
    exceeds the target, the count starts at the cap, since the shots then
    cost little next to it. Then calls with n / 5 and n shots are timed with
    `best_time`. The caller warms up first.

    Args:
        run (callable): Takes a shot count and runs one call with that many shots.
        cap (int): Most shots per call, from the budget.
        settings (Settings): The run's settings.

    Returns:
        Measured: Microseconds per shot, and the larger shot count.

    Raises:
        Skip: If the shots that fit the cap cost too little next to the fixed
            cost to measure.
    """
    if cap < 2:
        raise Skip(f"one shot keeps more than the --budget of {settings.budget_mb:g} MB")
    one = elapsed(run, 1)
    shots = cap if one >= settings.target else min(8, cap)
    seconds = elapsed(run, shots)
    aim = max(settings.target, one)
    while shots < cap and seconds - one < aim:
        shots = _grow(shots, seconds - one, aim, cap)
        seconds = elapsed(run, shots)
    if seconds - one < 0.25 * one:
        raise Skip(f"the {shots} shots that fit the budget took {seconds - one:.3g} s next to a fixed cost "
                   f"of {one:.3g} s per call, too little to measure their cost. Raise --budget")
    small = max(1, shots // 5)
    if shots <= small:
        raise Skip("too few shots fit the budget to separate the cost per shot from the fixed cost")
    t_small = best_time(lambda: run(small), settings)
    t_large = best_time(lambda: run(shots), settings)
    if t_large - t_small < 0.1 * t_small:
        raise Skip(f"{shots - small} more shots added {t_large - t_small:.3g} s to a call of {t_small:.3g} s, "
                   f"too little to measure their cost next to the jitter of the fixed cost. Raise --budget")
    return Measured((t_large - t_small) / (shots - small) * 1e6, shots)


def auto_itemsize(q: int) -> int:
    """Bytes per value of dtype="auto": the narrowest of uint8, uint16 and uint32 that holds q - 1."""
    return 1 if q <= 2 ** 8 else 2 if q <= 2 ** 16 else 4


@row("frame", "frame simulator, simulate(shots), marginal", "us/shot")
def frame(case: Case) -> Measured:
    # Program.simulate(shots=n + 1) runs the reference shot and n frame shots, and builds a
    # MeasurementResult per record per shot. Each call builds the Program, so its fixed cost
    # cancels in the difference that marginal_cost takes.
    from sdim import Program
    case.check("tableau shot")
    Program(case.small_circuit).simulate(shots=9, raw_detector_output=True)  # warm-up
    cap = shots_in_budget(case.settings, FRAME_BYTES_PER_RECORD * case.records_per_shot)
    return marginal_cost(lambda shots: Program(case.circuit).simulate(shots=shots + 1, raw_detector_output=True),
                         cap, case.settings)


@row("sample_detectors", 'frame simulator, sample_detectors (dtype="auto"), marginal', "us/shot")
def sample_detectors(case: Case) -> Measured:
    # Program.sample_detectors(n) runs the reference shot and n frame shots, and returns the detector
    # and observable values as arrays. Timed apart from the reference shot, as the frame row is.
    from sdim import Program
    case.check("tableau shot")
    Program(case.small_circuit).sample_detectors(8, dtype="auto")  # warm-up
    cap = shots_in_budget(case.settings, auto_itemsize(case.q) * case.detector_gates)
    return marginal_cost(lambda shots: Program(case.circuit).sample_detectors(shots, dtype="auto"),
                         cap, case.settings)


@row("sample_measurements", 'frame simulator, sample_measurements (dtype="auto"), marginal', "us/shot")
def sample_measurements(case: Case) -> Measured:
    # Program.sample_measurements(n) returns every M, M_X and RESET record of n frame shots as one array.
    from sdim import Program
    case.check("tableau shot")
    Program(case.small_circuit).sample_measurements(8, dtype="auto")  # warm-up
    cap = shots_in_budget(case.settings, auto_itemsize(case.q) * case.records_per_shot)
    return marginal_cost(lambda shots: Program(case.circuit).sample_measurements(shots, dtype="auto"),
                         cap, case.settings)


@row("to_lines", "dem.to_lines()", "s")
def to_lines(case: Case) -> float:
    return case.shared("dem.to_lines()", lambda: elapsed(case.dem.to_lines))


@row("to_generator_lines", "dem.to_generator_lines()", "s")
def to_generator_lines(case: Case) -> float:
    return case.shared("dem.to_generator_lines()", lambda: elapsed(case.dem.to_generator_lines))


def check_edge_model(case: Case, decoder, dem) -> None:
    """
    Raises `Blocked` if the edge model that `decoder` compiles from for `dem` failed in its row.

    A decoder whose `edges` setting resolves to "lines" (or that has no such
    setting) compiles from `dem.to_lines()`, and one on "generators" from
    `dem.to_generator_lines()`. The above-threshold DEM has the mechanisms of
    the point's DEM with other probabilities, so the same rows stand for it.
    """
    edges = decoder.resolved_params(dem).get("edges", "lines")
    case.check("dem.to_lines()" if edges == "lines" else "dem.to_generator_lines()")


def _settings_text(decoder, dem) -> str:
    """The decoder's settings as they resolve for `dem`, as "name=value, ...", sorted by name."""
    return ", ".join(f"{k}={v}" for k, v in sorted(decoder.resolved_params(dem).items()))


def compiled_decoder(case: Case, label: str, decoder, above: bool = False) -> tuple[object, float]:
    """
    `decoder` compiled for the point's DEM, and the seconds of its fastest compile.

    One call of `compile_decoder_for_dem` on the L = 3 DEM warms up the
    imports and numba kernels. Then `best_time` times the compile for the
    point's DEM. The compiled decoder is shared under the label and the
    settings as they resolve for the DEM, so the compile row and the decode
    row of a decoder compile once, and a row whose settings resolve to those
    of an earlier row reuses its decoder.

    Args:
        case (Case): The point.
        label (str): Name of the decoder in the shared value's name.
        decoder (shepherd.decoder.Decoder): The decoder, with its settings.
        above (bool): Compile for `case.above_dem` instead of `case.dem`.

    Returns:
        tuple: The compiled decoder and the seconds of the fastest compile.
    """
    dem = case.above_dem if above else case.dem
    name = f"{label} compile{' above threshold' if above else ''} ({_settings_text(decoder, dem)})"

    def build():
        check_edge_model(case, decoder, dem)
        decoder.compile_decoder_for_dem(case.small_dem)
        out = [None]

        def call():
            out[0] = None                     # free the last decoder before the next compile
            out[0] = decoder.compile_decoder_for_dem(dem)
        seconds = best_time(call, case.settings)
        return out[0], seconds
    return case.shared(name, build)


def decode_cost(case: Case, label: str, decoder, above: bool = False) -> Measured:
    """
    Microseconds per shot that `decoder` takes on the point's detector samples.

    The decoder comes from `compiled_decoder`, compiled outside the timing,
    and is released after the measurement so that later stages do not hold
    it. The measurement is shared like the compiled decoder, so a row whose
    settings resolve to those of an earlier row repeats its value without
    compiling again.

    Args:
        case (Case): The point.
        label (str): Name of the decoder in the shared values' names.
        decoder (shepherd.decoder.Decoder): The decoder, with its settings.
        above (bool): Decode samples of `case.above_dem` instead of `case.dem`.

    Returns:
        Measured: Microseconds per shot, and the shots of each timed call.
    """
    dem = case.above_dem if above else case.dem
    where = f"{' above threshold' if above else ''} ({_settings_text(decoder, dem)})"

    def measure() -> Measured:
        compiled = compiled_decoder(case, label, decoder, above)[0]
        samples = case.above_detectors if above else case.decoder_detectors
        return time_per_shot(lambda shots: compiled.decode_shots(samples[:shots]), len(samples), case.settings)
    try:
        return case.shared(f"{label} decode{where}", measure)
    finally:
        case.release(f"{label} compile{where}")


def _need_pymatching() -> None:
    import importlib.util
    if importlib.util.find_spec("pymatching") is None:
        raise Skip('pymatching is not installed. Install it with: pip install -e "./shepherd[mwpm]"')


@row("union_find_compile", "union-find compile, compile_decoder_for_dem", "s")
def union_find_compile(case: Case) -> float:
    from shepherd.decoders.union_find import QuditUnionFindDecoder
    return compiled_decoder(case, "union-find", QuditUnionFindDecoder())[1]


@row("union_find", "union-find decoder", "us/shot")
def union_find(case: Case) -> Measured:
    from shepherd.decoders.union_find import QuditUnionFindDecoder
    return decode_cost(case, "union-find", QuditUnionFindDecoder())


@row("union_find_lines", 'union-find decoder, edges="lines"', "us/shot", needs=("to_lines",))
def union_find_lines(case: Case) -> Measured:
    # Compiles from dem.to_lines() at every q, so the to_lines row, which every run with this
    # row measures first, blocks it where to_lines fails.
    from shepherd.decoders.union_find import QuditUnionFindDecoder
    return decode_cost(case, "union-find", QuditUnionFindDecoder(edges="lines"))


@row("union_find_above", "union-find decoder, above threshold", "us/shot", option="--above-threshold")
def union_find_above(case: Case) -> Measured:
    # Above threshold one cluster spans most of the model and takes the sparse elimination.
    from shepherd.decoders.union_find import QuditUnionFindDecoder
    return decode_cost(case, "union-find", QuditUnionFindDecoder(), above=True)


@row("union_find_above_fill", "union-find sparse fill, above threshold", "MB", option="--above-threshold")
def union_find_above_fill(case: Case) -> Measured:
    # The live bytes of the largest sparse elimination over the first FILL_SHOTS shots: 28 per
    # node of E and 8 per entry of R. The arrays that hold them can be up to twice that.
    from shepherd.decoders.union_find import QuditUnionFindDecoder
    decoder = QuditUnionFindDecoder()
    compiled = compiled_decoder(case, "union-find", decoder, above=True)[0]
    case.release(f"union-find compile above threshold ({_settings_text(decoder, case.above_dem)})")
    samples = case.above_detectors[:FILL_SHOTS]
    compiled.decode_shots(samples)
    if not compiled.last_sparse_rows.any():
        raise Skip(f"no cluster of the first {len(samples)} shots took the sparse elimination")
    nodes, entries = compiled.last_sparse_fill
    return Measured((28 * nodes + 8 * entries) / 2 ** 20, len(samples))


@row("pymatching_compile", "pymatching compile, compile_decoder_for_dem", "s")
def pymatching_compile(case: Case) -> float:
    _need_pymatching()
    from shepherd.decoders.pymatching_binarized_qudit_syndromes import MatchingDecoder
    return compiled_decoder(case, "pymatching", MatchingDecoder())[1]


@row("pymatching", "pymatching decoder", "us/shot")
def pymatching(case: Case) -> Measured:
    _need_pymatching()
    from shepherd.decoders.pymatching_binarized_qudit_syndromes import MatchingDecoder
    return decode_cost(case, "pymatching", MatchingDecoder())


@row("pymatching_keppens", "pymatching_keppens decoder", "us/shot")
def pymatching_keppens(case: Case) -> Measured:
    # Its node and pair caps refuse a graph that grows with q before it calls dem.to_lines(),
    # with a ValueError that names the decoders to use instead, so the cell reads "refused".
    # So it compiles before it checks the to_lines row, which would otherwise block it at the
    # q where to_lines fails. Within the caps the DEM has at most 2**21 (line, power) pairs, so
    # its to_lines call is small.
    _need_pymatching()
    from shepherd.decoders.pymatching_keppens import KeppensMatchingDecoder
    decoder = KeppensMatchingDecoder()
    compiled = decoder.compile_decoder_for_dem(case.dem)
    samples = case.decoder_detectors
    return time_per_shot(lambda shots: compiled.decode_shots(samples[:shots]), len(samples), case.settings)


# ------------------------------------------------------------------ one point, in its own process

def reset_peak_rss() -> bool:
    """
    Sets the process's peak RSS back to its current RSS. Linux only.

    Returns:
        bool: Whether the peak was reset. Without it, `peak_rss_mb` returns
            the peak since the process started.
    """
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return True
    except OSError:
        return False


def peak_rss_mb() -> float:
    """The process's peak RSS in MB, since the last `reset_peak_rss` where that works."""
    if sys.platform == "win32":
        return _windows_peak_working_set_mb()
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2 ** 20 if sys.platform == "darwin" else peak / 1024


def _windows_peak_working_set_mb(pid: int | None = None) -> float | None:
    """
    The peak working set in MB of process `pid` (default: this process), from
    GetProcessMemoryInfo. Windows has neither /proc nor the resource module.
    """
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    process_query_limited_information, process_vm_read = 0x1000, 0x0010
    handle = (kernel32.GetCurrentProcess() if pid is None
              else kernel32.OpenProcess(process_query_limited_information | process_vm_read, False, pid))
    if not handle:
        return None
    try:
        counters = Counters(cb=ctypes.sizeof(Counters))
        if not kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return None
        return counters.PeakWorkingSetSize / 2 ** 20
    finally:
        if pid is not None:
            kernel32.CloseHandle(handle)


def run_stage(r: Row, case: Case) -> dict:
    """
    Runs one row on one point. The parent enforces the time limit.

    Args:
        r (Row): The row.
        case (Case): The point.

    Returns:
        dict: The cell: "key", "status" ("ok" or the text of a failed cell),
            "value" and "shots" when ok, "message" otherwise, "seconds" of
            the stage and "peak_rss_mb" during it.
    """
    # Objects from the imports and from earlier stages, such as the circuit and the DEM, move to
    # the permanent generation. Garbage collections during this stage then scan only the objects
    # that the stage creates, and elapsed() can collect before each timed call at little cost.
    gc.collect()
    gc.freeze()
    reset_peak_rss()
    start = time.perf_counter()
    cell: dict = {"key": r.key}
    try:
        out = r.measure(case)
        measured = out if isinstance(out, Measured) else Measured(float(out))
        cell.update(status="ok", value=measured.value, shots=measured.shots)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as e:
        cell.update(status=status_of(e), message=describe(e))
        if cell["status"] == "error":
            traceback.print_exc()
    cell["seconds"] = time.perf_counter() - start
    cell["peak_rss_mb"] = peak_rss_mb()
    return cell


def _emit(obj: dict) -> None:
    print(MESSAGE + json.dumps(obj), flush=True)


def point_main(q: int, L: int, settings: Settings, keys: list[str], failures: dict) -> int:
    """
    Measures the rows `keys` at the point (q, L) and writes result lines to stdout.

    This runs in the point's own process. It caps the address space and
    writes a first line with the versions and the numba thread count. Then,
    for each stage, it writes a line when the stage starts, a line when the
    stage starts and finishes building a shared value, and the cell.

    Args:
        q (int): Dimension.
        L (int): Code size.
        settings (Settings): The run's settings.
        keys (list of str): Keys of the rows to measure.
        failures (dict): Values that failed in an earlier process of this
            point (see `Case`).

    Returns:
        int: 0.
    """
    capped = False
    if settings.memory_limit_gb > 0:
        try:
            import resource
            cap = int(settings.memory_limit_gb * 2 ** 30)
            resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
            capped = True
        except (ImportError, ValueError, OSError):
            pass

    from importlib.metadata import version

    import numba
    import numpy
    from sdim.dem import _thread_count
    _emit({"hello": {
        "sdim": version("sdim"), "shepherd": version("shepherd"), "numba": numba.__version__,
        "numpy": numpy.__version__, "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        # The count that sdim's DEM build and DEM sampler use.
        "numba_threads": _thread_count(),
        "memory_capped": capped, "stage_peak": reset_peak_rss(),
    }})
    case = Case(q, L, settings, failures, events=lambda event, name: _emit({event: name}))
    for r in ROWS:
        if r.key in keys:
            _emit({"start": r.key})
            _emit(run_stage(r, case))
    return 0


# ------------------------------------------------------------------ the parent

def _process_peak_rss_mb(pid: int) -> float | None:
    """The peak RSS of process `pid` in MB, from /proc, or None where that cannot be read."""
    if sys.platform == "win32":
        return _windows_peak_working_set_mb(pid)
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


def _progress(label: str, cell: dict, rows: list[Row]) -> None:
    r = next(r for r in rows if r.key == cell["key"])
    peak = f", peak {cell['peak_rss_mb']:.0f} MB" if cell.get("peak_rss_mb") is not None else ""
    print(f"{label} {cell['key']}: {cell_text(cell, r)} ({cell.get('seconds', 0):.1f} s{peak})",
          file=sys.stderr, flush=True)


@dataclass
class ProcessRun:
    """
    What one process of a point did.

    Attributes:
        hello (dict): Its first line (versions, thread count), or {}.
        cells (dict): The cells of the stages it finished, by row key.
        stage (str or None): The row key of the stage that was running when
            the process ended, or None if it ended outside a stage.
        building (list of str): The shared values that stage was building,
            outermost first.
        timed_out (bool): Whether the parent stopped the process.
        returncode (int or None): The process's exit status.
        seconds (float): How long the unfinished stage ran.
        peak_rss_mb (float or None): The unfinished stage's peak RSS.
    """
    hello: dict
    cells: dict
    stage: str | None = None
    building: list = None
    timed_out: bool = False
    returncode: int | None = None
    seconds: float = 0.0
    peak_rss_mb: float | None = None


def run_process(q: int, L: int, settings: Settings, rows: list[Row], failures: dict, env: dict,
                label: str) -> ProcessRun:
    """
    Runs `rows` at the point (q, L) in a new process, and stops it if a stage runs past the time limit.

    The parent kills the process when a stage has run for `settings.time_limit`
    seconds, or when the process has written nothing for `STARTUP_SECONDS`
    outside a stage. Killing it stops numba kernels too, which no signal
    inside the process can interrupt. Just before the kill, the parent reads
    the process's peak RSS from /proc.

    Args:
        q (int): Dimension.
        L (int): Code size.
        settings (Settings): The run's settings.
        rows (list of Row): The rows to measure, in order.
        failures (dict): Values that failed in an earlier process of this point.
        env (dict): Environment of the process.
        label (str): Text that starts the progress lines on stderr.

    Returns:
        ProcessRun: What the process did.
    """
    command = [sys.executable, os.path.abspath(__file__), "--point", f"{q},{L}",
               "--point-settings", json.dumps(asdict(settings)), "--point-failures", json.dumps(failures),
               "--rows", *[r.key for r in rows]]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True, env=env)
    lines: queue.Queue = queue.Queue()

    def read() -> None:
        for line in process.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=read, daemon=True).start()
    run = ProcessRun({}, {}, building=[])
    deadline = time.monotonic() + STARTUP_SECONDS
    started = time.monotonic()
    while True:
        try:
            line = lines.get(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            run.timed_out = True
            run.peak_rss_mb = _process_peak_rss_mb(process.pid)
            process.kill()
            break
        if line is None:
            break
        if not line.startswith(MESSAGE):
            sys.stderr.write(line)
            continue
        message = json.loads(line[len(MESSAGE):])
        if "hello" in message:
            run.hello = message["hello"]
        elif "start" in message:
            run.stage, run.building = message["start"], []
            started = time.monotonic()
            deadline = started + settings.time_limit
        elif "building" in message:
            run.building.append(message["building"])
        elif "built" in message:
            if run.building and run.building[-1] == message["built"]:
                run.building.pop()
        else:
            run.cells[message["key"]] = message
            run.stage = None
            deadline = time.monotonic() + STARTUP_SECONDS
            _progress(label, message, rows)
    process.wait()
    run.returncode = process.returncode
    if run.stage is not None:
        run.seconds = time.monotonic() - started
    return run


def run_point(q: int, L: int, settings: Settings, rows: list[Row], env: dict, label: str) -> tuple[dict, dict]:
    """
    Measures one point and collects its cells.

    The rows run in a new process (see `run_process`). When the parent stops
    that process because a stage ran past the time limit, the stage gets the
    cell "timeout". When the process ends on its own inside a stage, the stage
    gets "crashed". Either way, the shared values the stage was building are
    recorded as failed, and the rows after it run in another new process
    that gets this record, so rows that need those values are blocked. When
    the process ends outside a stage before the last row, as when it fails to
    start, the rows left get "not run".

    Args:
        q (int): Dimension.
        L (int): Code size.
        settings (Settings): The run's settings.
        rows (list of Row): The rows to measure.
        env (dict): Environment of the processes.
        label (str): Text that starts the progress lines on stderr.

    Returns:
        tuple[dict, dict]: The first line of the first process (versions,
            thread count), or {} if none wrote one, and the cells by row key.
    """
    hello: dict = {}
    cells: dict[str, dict] = {}
    failures: dict[str, list[str]] = {}
    pending = list(rows)
    while pending:
        run = run_process(q, L, settings, pending, failures, env, label)
        hello = hello or run.hello
        cells.update(run.cells)
        if run.stage is None:
            why = (f"wrote nothing for {STARTUP_SECONDS} s" if run.timed_out
                   else f"ended with status {run.returncode}")
            for r in pending:
                if r.key not in cells:
                    cells[r.key] = {"key": r.key, "status": "not run",
                                    "message": f"the point's process {why} before this stage"}
            break
        if run.timed_out:
            status, reason = "timeout", f"timeout after {settings.time_limit:g} s"
        else:
            status, reason = "crashed", f"the process ended with status {run.returncode}"
        cell = {"key": run.stage, "status": status, "message": reason, "seconds": run.seconds}
        if run.peak_rss_mb is not None:
            cell["peak_rss_mb"] = run.peak_rss_mb
        cells[run.stage] = cell
        _progress(label, cell, rows)
        for name in run.building:
            failures[name] = [run.building[-1], reason]
        pending = [r for r in pending if r.key not in cells]
    return hello, cells


def fit_exponent(xs: list[float], ys: list[float]) -> float | None:
    """
    The least-squares slope of log(y) against log(x).

    Args:
        xs (list of float): Positive values of the swept variable.
        ys (list of float): Positive values of the row.

    Returns:
        float or None: The exponent k of y ~ x**k, or None with fewer than two distinct x.
    """
    points = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if x > 0 and y > 0]
    if len({x for x, _ in points}) < 2:
        return None
    mx = sum(x for x, _ in points) / len(points)
    my = sum(y for _, y in points) / len(points)
    return (sum((x - mx) * (y - my) for x, y in points)
            / sum((x - mx) ** 2 for x, _ in points))


def three_digits(value: float) -> str:
    """`value` with three significant digits, keeping trailing zeros (1.00, 14.0, 231, 0.0152)."""
    if value == 0 or not math.isfinite(value):
        return f"{value:g}"
    decimals = max(0, 2 - math.floor(math.log10(abs(value))))
    return f"{value:.{decimals}f}"


def format_value(value: float, unit: str) -> str:
    """
    A value as the tables print it.

    Args:
        value (float): The value.
        unit (str): Its unit. "count" prints an integer with thousands
            separators, "s" and "us/shot" three significant digits, and any
            other unit four significant digits.

    Returns:
        str: The formatted value.
    """
    if unit == "count":
        return f"{int(value):,}"
    if unit in ("s", "us/shot"):
        return three_digits(value)
    return f"{value:.4g}"


def cell_text(cell: dict, r: Row) -> str:
    """The text of a cell in the value table: the value, or the status of a stage that did not finish."""
    return format_value(cell["value"], r.unit) if cell["status"] == "ok" else cell["status"]


def table_lines(head: list[str], body: list[list[str]], left: int) -> list[str]:
    """An aligned text table. The first `left` columns are left-aligned, the others right-aligned."""
    widths = [max(len(line[j]) for line in [head] + body) for j in range(len(head))]

    def line(cols: list[str]) -> str:
        return "  ".join(c.ljust(w) if j < left else c.rjust(w)
                         for j, (c, w) in enumerate(zip(cols, widths))).rstrip()

    return [line(head), "  ".join("-" * w for w in widths)] + [line(b) for b in body]


def sweep_report(sweep: Sweep, rows: list[Row], cells: list[dict[str, dict]]) -> tuple[list[str], dict]:
    """
    The printed tables of one sweep, and its results for `--json`.

    Args:
        sweep (Sweep): The sweep.
        rows (list of Row): The rows measured.
        cells (list of dict): For each point, its cells by row key.

    Returns:
        tuple[list[str], dict]: The lines to print, and the sweep's results.
    """
    columns = [sweep.column(q, L) for q, L in sweep.points]
    position = {"L": 1, "q": 0}.get(sweep.variable)
    result = {"name": sweep.name, "title": sweep.title, "variable": sweep.variable,
              "points": [list(p) for p in sweep.points], "rows": {}}
    values, memory, shots, notes = [], [], [], []
    for r in rows:
        row_cells = [c[r.key] for c in cells]
        exponent = None
        if position is not None:
            # The fit takes logarithms, so it uses the cells with a positive value. The count says how many.
            done = [(p[position], c["value"]) for p, c in zip(sweep.points, row_cells)
                    if c["status"] == "ok" and c["value"] > 0]
            exponent = fit_exponent([x for x, _ in done], [y for _, y in done])
            fit = "-" if exponent is None else f"{exponent:.2f}"
            if exponent is not None and len(done) < len(row_cells):
                fit += f" ({len(done)}/{len(row_cells)})"
            values.append([r.label, r.unit] + [cell_text(c, r) for c in row_cells] + [fit])
        else:
            values.append([r.label, r.unit] + [cell_text(c, r) for c in row_cells])
        memory.append([r.label] + [f"{c['peak_rss_mb']:.0f}" if "peak_rss_mb" in c else "-" for c in row_cells])
        if any(c.get("shots") for c in row_cells):
            shots.append([r.label] + [f"{c['shots']:,}" if c.get("shots") else "-" for c in row_cells])
        for column, c in zip(columns, row_cells):
            if c["status"] != "ok":
                notes.append(f"{r.label}, {column}: {c['status']}: {c['message']}")
        result["rows"][r.key] = {"label": r.label, "unit": r.unit, "exponent": exponent, "cells": row_cells}

    fit_head = [f"exponent in {sweep.variable}"] if position is not None else []
    lines = [f"== {sweep.title}", ""]
    lines += table_lines(["row", "unit"] + columns + fit_head, values, 2)
    lines += ["", "peak RSS per stage (MB)", ""]
    lines += table_lines(["row"] + columns, memory, 1)
    if shots:
        lines += ["", "shots per timed call", ""]
        lines += table_lines(["row"] + columns, shots, 1)
    if notes:
        lines += [""] + notes
    return lines, result


def header_lines(hello: dict, settings: Settings, rows: list[Row] = ()) -> list[str]:
    """The lines above the tables: versions, cores, numba threads, circuit and settings."""
    cores = os.cpu_count()
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else cores
    cores_text = f"{cores}" if available == cores else f"{cores} ({available} available to this process)"
    versions = (f"sdim {hello['sdim']}, shepherd {hello['shepherd']}, numba {hello['numba']}, "
                f"numpy {hello['numpy']}, Python {hello['python']}, {hello['platform']}") if hello else \
        "versions unknown: no point's process started"
    memory = (f"address space capped at {settings.memory_limit_gb:g} GB per point"
              if hello.get("memory_capped") else "no memory cap")
    peak = ("peak RSS reset at the start of each stage" if hello.get("stage_peak")
            else "peak RSS since the point's process started")
    above = ([f"above-threshold rows: the same circuit at p = {settings.above_noise:g}, "
              f"the sparse fill over the first {FILL_SHOTS} shots"]
             if any(r.option == "--above-threshold" for r in rows) else [])
    return [
        "sdim sampling benchmark",
        versions,
        f"cores {cores_text}, numba threads {hello.get('numba_threads', '?')}",
        f'circuit: surface_code(L, q), NoiseModel.circuit_level(q, {NOISE}, two_qudit="N2"), '
        f'LogicalErrorRate(q, rounds="d")',
        f"each point runs in a new process, {memory}, {peak}. A stage that runs past "
        f"{settings.time_limit:g} s is stopped with its process, and the later stages run in a new one",
        f"timed calls aim at {settings.target:g} s, best of up to {settings.repeats}, at most "
        f"{settings.max_shots:,} shots and {settings.budget_mb:g} MB of output each",
    ] + above


# ------------------------------------------------------------------ command line

def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"{text} is not a positive number")
    return value


def _at_least_2(text: str) -> int:
    value = int(text)
    if value < 2:
        raise argparse.ArgumentTypeError(f"{text} is less than 2")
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
        description="Prints the time and memory of sdim's DEM build, samplers and simulators and of "
                    "shepherd's decoders on surface-code memory circuits, over a distance sweep and a "
                    "dimension sweep, with the fitted exponent of each row.")
    parser.add_argument("--sweeps", nargs="+", choices=("distance", "dimension"),
                        help="sweeps to run (default: both, or none when --pairs is given)")
    parser.add_argument("--distances", nargs="+", type=_at_least_2, metavar="L",
                        help="code sizes of the distance sweep (default: " + " ".join(map(str, DISTANCES))
                             + ", with --quick " + " ".join(map(str, QUICK_DISTANCES)) + ")")
    parser.add_argument("--distance-q", type=_at_least_2, default=3, metavar="Q",
                        help="dimension of the distance sweep (default 3)")
    parser.add_argument("--dimensions", nargs="+", type=_at_least_2, metavar="Q",
                        help="dimensions of the dimension sweep (default: " + " ".join(map(str, DIMENSIONS)) + ")")
    parser.add_argument("--dimension-L", type=_at_least_2, default=5, metavar="L",
                        help="code size of the dimension sweep (default 5)")
    parser.add_argument("--pairs", nargs="+", type=_pair, metavar="Q,L",
                        help="also print a table of these (q, L) points, without a fit, such as 3,7 5,11")
    parser.add_argument("--quick", action="store_true",
                        help=f"a run of under a minute: distances {' '.join(map(str, QUICK_DISTANCES))}, "
                             f"timed calls of {QUICK.target:g} s, "
                             f"{QUICK.budget_mb:g} MB budget, {QUICK.time_limit:g} s per stage. "
                             f"The options below override it")
    parser.add_argument("--target", type=_positive_float,
                        help=f"seconds one timed call should take (default {FULL.target:g})")
    parser.add_argument("--repeats", type=_positive_int,
                        help=f"most timed calls per value, the fastest is reported (default {FULL.repeats})")
    parser.add_argument("--max-shots", type=_positive_int,
                        help=f"most shots per timed call (default {FULL.max_shots:,})")
    parser.add_argument("--budget", type=_positive_float, dest="budget_mb", metavar="MB",
                        help=f"most output per timed call, in MB (default {FULL.budget_mb:g})")
    parser.add_argument("--time-limit", type=_positive_float, metavar="SECONDS",
                        help=f"seconds per stage before it is stopped (default {FULL.time_limit:g})")
    parser.add_argument("--memory-limit", type=float, dest="memory_limit_gb", metavar="GB",
                        help=f"address-space cap of each point's process in GB, 0 for none "
                             f"(default {FULL.memory_limit_gb:g}, half the physical memory up to 8)")
    parser.add_argument("--threads", type=_positive_int,
                        help="numba threads (default: numba's, which is NUMBA_NUM_THREADS or the core count)")
    parser.add_argument("--above-threshold", nargs="?", type=_positive_float, const=ABOVE_NOISE,
                        dest="above_noise", metavar="P",
                        help=f"also run the above-threshold rows, which decode the circuit at noise P "
                             f"(default {ABOVE_NOISE:g}). They are slow at large L")
    parser.add_argument("--rows", nargs="+", metavar="KEY",
                        help="measure only these rows, by key (see --list-rows), including rows that "
                             "an option adds")
    parser.add_argument("--list-rows", action="store_true", help="print the row keys and exit")
    parser.add_argument("--json", metavar="PATH", help="also write the results to this JSON file")
    # Used by run_point: measure one point in this process and write result lines.
    parser.add_argument("--point", type=_pair, help=argparse.SUPPRESS)
    parser.add_argument("--point-settings", help=argparse.SUPPRESS)
    parser.add_argument("--point-failures", default="{}", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.rows:
        unknown = [k for k in args.rows if k not in {r.key for r in ROWS}]
        if unknown:
            parser.error(f"unknown row key {', '.join(unknown)}. Known keys: {', '.join(r.key for r in ROWS)}")
    return args


def select_rows(keys: list[str] | None, options: dict[str, bool]) -> list[Row]:
    """
    The rows of a run, in registration order: the rows `keys` names, or, without `keys`, the
    default rows and the rows of the options that are on. Either way, the rows that a chosen
    row needs (`Row.needs`) are added.

    Args:
        keys (list of str or None): The keys given to `--rows`, or None.
        options (dict): Option name -> whether it is on, such as {"--above-threshold": False}.

    Returns:
        list of Row: The rows to measure.
    """
    chosen = {r.key for r in ROWS if (r.key in keys if keys else r.option is None or options[r.option])}
    for r in reversed(ROWS):              # a row's needs are registered before it
        if r.key in chosen:
            chosen.update(r.needs)
    return [r for r in ROWS if r.key in chosen]


def settings_from(args: argparse.Namespace) -> Settings:
    """The run's settings: `QUICK` or `FULL`, with the options given on the command line."""
    names = ("target", "repeats", "max_shots", "budget_mb", "time_limit", "memory_limit_gb", "above_noise")
    given = {name: getattr(args, name) for name in names if getattr(args, name) is not None}
    return replace(QUICK if args.quick else FULL, **given)


def sweeps_from(args: argparse.Namespace) -> list[Sweep]:
    """The sweeps to run, in order, from the command line."""
    names = args.sweeps if args.sweeps is not None else ([] if args.pairs else ["distance", "dimension"])
    sweeps = []
    if "distance" in names:
        distances = args.distances or (QUICK_DISTANCES if args.quick else DISTANCES)
        sweeps.append(distance_sweep(args.distance_q, tuple(distances)))
    if "dimension" in names:
        sweeps.append(dimension_sweep(args.dimension_L, tuple(args.dimensions or DIMENSIONS)))
    if args.pairs:
        title = "pairs, " + ", ".join(f"(q, L) = ({q}, {L})" for q, L in args.pairs)
        sweeps.append(Sweep("pairs", title, "", tuple(args.pairs)))
    return sweeps


def main(argv: list[str] | None = None) -> int:
    """
    Runs the benchmark and prints the tables.

    Args:
        argv (list of str, optional): Command-line arguments. sys.argv[1:] if None.

    Returns:
        int: 0 once the tables are printed. A stage that fails shows that in
            its cell and does not change the status.
    """
    args = parse_args(argv)
    if args.list_rows:
        width = max(len(r.key) for r in ROWS)
        for r in ROWS:
            print(f"{r.key:<{width}}  {r.unit:<8} {r.label}" + (f" (with {r.option})" if r.option else ""))
        return 0
    options = {"--above-threshold": args.above_noise is not None}
    rows = select_rows(args.rows, options)
    if args.point:
        settings = Settings(**json.loads(args.point_settings))
        return point_main(*args.point, settings, [r.key for r in rows], json.loads(args.point_failures))

    settings = settings_from(args)
    env = dict(os.environ)
    if args.threads:
        env["NUMBA_NUM_THREADS"] = str(args.threads)
    start = time.perf_counter()
    hello: dict = {}
    reports, results = [], []
    for sweep in sweeps_from(args):
        sweep_start = time.perf_counter()
        cells = []
        for q, L in sweep.points:
            point_hello, point_cells = run_point(q, L, settings, rows, env, f"[{sweep.name} {sweep.column(q, L)}]")
            hello = hello or point_hello
            cells.append(point_cells)
        lines, result = sweep_report(sweep, rows, cells)
        result["seconds"] = time.perf_counter() - sweep_start
        reports.append(lines + ["", f"{sweep.name} sweep took {result['seconds']:.0f} s"])
        results.append(result)

    print("\n".join(header_lines(hello, settings, rows)))
    for lines in reports:
        print()
        print("\n".join(lines))
    total = time.perf_counter() - start
    print()
    print(f"whole run took {total:.0f} s")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"versions": hello, "settings": asdict(settings), "seconds": total, "sweeps": results}, f,
                      indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
