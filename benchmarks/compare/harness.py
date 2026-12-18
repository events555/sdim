"""
What the runner and the adapters share: the job protocol, timing, statistics and fits.

The runner (run.py) starts one adapter process per tool and circuit, in the tool's own virtual
environment, and writes one job to its stdin as JSON:

    {"spec": Spec.to_dict(), "steps": [...], "skip": [...], "settings": {...}}

The adapter answers with one JSON object per line on stdout:

    {"event": "hello", "tool": ..., "versions": {...}, "pid": ..., "threads": ...}
    {"event": "start", "step": ...}
    {"event": "result", "step": ..., "status": ..., ...}      (see `serve`)
    {"event": "done"}

It runs the steps in order and reports every one of them, including those it cannot run. The
runner watches the clock between "start" and "result"; a step that runs past the per-cell timeout
is killed and recorded as "timeout", and the runner starts a new adapter for the steps after it.
`skip` names such steps, so that the steps that need them report "blocked" at once.

An adapter is a module that calls `serve(tool, versions, steps)`, where `steps` maps each step it
implements to a `Step`. Steps that the adapter does not list report "not supported". Anything a
step writes to stdout goes to stderr, so a chatty tool cannot break the protocol.

This module needs only the standard library at import time; NumPy is imported where needed, and
every tool's environment has it.
"""

from __future__ import annotations

import json
import math
import os
import platform
import statistics
import sys
import time
import traceback
from dataclasses import dataclass, field, replace

try:
    import resource
except ImportError:  # Windows: no getrusage, and no peak memory in the results
    resource = None
from typing import Callable

PROTOCOL = 1

# Every status a cell can have. "ok" carries numbers; the others are table entries of their own.
STATUSES = ("ok", "not supported", "refused", "error", "timeout", "memory", "blocked", "crashed",
            "unavailable")

# The environment variables that bound the threads of the usual numeric libraries.
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS")

# The steps, in the order an adapter runs them. Each tool implements the ones it has an
# equivalent for. Times are in seconds, per call or per shot (see `unit` of each result).
STEP_INFO = {
    "build": "IR to the tool's circuit object (per call)",
    "dem": "detector error model from the circuit (per call)",
    "frame_compile": "frame / circuit sampler set-up, first call holds compile or JIT (per call)",
    "frame_sample": "detector and observable samples from the circuit sampler (per shot)",
    "measure_sample": "measurement samples from the circuit sampler (per shot)",
    "dem_compile": "DEM sampler set-up (per call)",
    "dem_sample": "detector and observable samples from the DEM sampler (per shot)",
    "decoder_compile": "decoder built from the DEM (per call)",
    "decode": "decoding sampled detectors (per shot)",
    "ler": "logical error rate with the decoder (count of failures in `shots`)",
    "stats_frame": "detector / observable statistics of the circuit sampler",
    "stats_dem": "detector / observable statistics of the DEM sampler",
    "stats_measure": "measurement statistics of the circuit sampler",
    "dem_lines": "the DEM as a list of mechanisms, for mechanism-by-mechanism comparison",
}


class NotSupported(Exception):
    """The tool has no equivalent of the step, or cannot run this circuit (says why)."""


class Refused(Exception):
    """The tool raised for its own documented limit on this input (says which)."""


@dataclass
class Settings:
    """
    How hard to measure.

    Attributes:
        repeats (int): Timed calls after the warm-up; the cell shows their median and spread.
        warmups (int): Untimed calls after the first (timed, reported apart) call.
        target (float): Seconds a timed per-shot batch aims at.
        min_shots (int): Shots of the first (compile / JIT) sampling call.
        min_batch (int): Smallest batch for per-shot timing, so that a fixed cost per call (a
            reference shot, a conversion) is spread over many shots as in real use.
        max_shots (int): Largest batch for per-shot timing.
        max_values (int): Largest batch for per-shot timing in values: `Context` lowers
            `max_shots` to this over the circuit's widest record (its measurements, or its
            detectors and observables), the same for every tool, so that a batch of a large
            circuit stays well inside the memory limit (not below `min_batch`).
        shots (int): Shots of the statistics and logical-error-rate steps.
        chunk (int): Shots per sampling call in those steps.
        seed (int): Base seed.
        threads (int): Threads the tool may use.
        timeout (float): Seconds per cell, enforced by the runner.
        memory_mb (int): Resident memory per adapter, enforced by the runner.
        options (dict): Tool-specific options from the suite.
    """
    repeats: int = 5
    warmups: int = 1
    target: float = 1.0
    min_shots: int = 16
    min_batch: int = 4096
    max_shots: int = 1 << 20
    max_values: int = 1 << 28
    shots: int = 100_000
    chunk: int = 1 << 16
    seed: int = 12345
    threads: int = 1
    timeout: float = 300.0
    memory_mb: int = 2048
    options: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "Settings":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class Step:
    """
    One step of an adapter.

    Attributes:
        run (Callable[[Context], dict]): Does the step and returns the result fields: "unit",
            "first", "values", "shots", "extra" (all optional). Raises NotSupported or Refused
            for a cell that is not a number.
        needs (tuple[str, ...]): Steps whose failure blocks this one.
    """
    run: Callable
    needs: tuple = ()


class Context:
    """
    What the steps of one job share: the spec, the settings, the IR circuit, and a cache.

    `get(name, make)` returns the cached value of `name`, calling `make()` the first time, so a
    step can use what an earlier step built and still run alone after a timeout. Its settings
    are the job's, with `max_shots` lowered by `max_values` (see `Settings`).
    """

    def __init__(self, spec, settings: Settings):
        from circuits import build
        self.spec = spec
        self.ir = build(spec)
        width = max(self.ir.num_records, self.ir.num_detectors + self.ir.num_observables, 1)
        cap = max(settings.min_batch, settings.max_values // width)
        self.settings = replace(settings, max_shots=min(settings.max_shots, cap))
        self.cache: dict = {}

    def get(self, name: str, make: Callable):
        if name not in self.cache:
            self.cache[name] = make()
        return self.cache[name]


# --------------------------------------------------------------------------------------------
# Timing


def time_call(fn: Callable, settings: Settings, *, prepare: Callable | None = None) -> dict:
    """
    Times fn(): the first call alone, then `warmups` untimed calls, then `repeats` timed ones.

    If supplied, prepare() builds the single argument to fn outside each timed interval.

    Returns:
        dict: {"unit": "s", "first": seconds, "values": [seconds, ...]}.
    """
    def once():
        args = () if prepare is None else (prepare(),)
        t = time.perf_counter()
        fn(*args)
        return time.perf_counter() - t

    first = once()
    for _ in range(settings.warmups):
        once()
    values = [once() for _ in range(settings.repeats)]
    return {"unit": "s", "first": first, "values": values}


def time_per_shot(sample: Callable[[int], object], settings: Settings) -> dict:
    """
    Times sample(n) per shot.

    The first call, with `min_shots`, is reported alone (it holds any compile or JIT). The batch
    then grows until one call takes `target` seconds and holds at least `min_batch` shots, or
    reaches `max_shots`, and `repeats` calls of that batch give the values, in seconds per shot.

    Returns:
        dict: {"unit": "s/shot", "first": seconds of the first call, "values": [...],
            "shots": batch}.
    """
    t = time.perf_counter()
    sample(settings.min_shots)
    first = time.perf_counter() - t
    n = settings.min_shots
    while True:
        t = time.perf_counter()
        sample(n)
        elapsed = time.perf_counter() - t
        if (elapsed >= settings.target and n >= settings.min_batch) or n >= settings.max_shots:
            break
        grow = settings.target / max(elapsed, 1e-6)
        n = min(settings.max_shots, max(2 * n, int(n * min(grow, 16))))
    for _ in range(max(0, settings.warmups - 1)):
        sample(n)
    values = []
    for _ in range(settings.repeats):
        t = time.perf_counter()
        sample(n)
        values.append((time.perf_counter() - t) / n)
    return {"unit": "s/shot", "first": first, "values": values, "shots": n}


def summarize(values) -> dict:
    """Median, min and max of a list of numbers (empty dict for none)."""
    if not values:
        return {}
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def peak_rss_mb() -> float | None:
    """Peak resident memory of this process in MiB, or None without getrusage."""
    if resource is None:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2 ** 20 if sys.platform == "darwin" else peak / 1024


# --------------------------------------------------------------------------------------------
# Statistics


# Coefficients c of the joint-value tests (the rate of D_i + c D_j != 0 mod q) when q is larger
# than an accumulator's hist_max_d; at smaller q every c in 1..q-1 is tested.
LARGE_D_COEFFS = (1, -1, 2)
# Pair entries (shots x co-firing pairs) handled at once by the joint-value counts.
_PAIR_BLOCK = 1 << 21


def linear_coeffs(d: int, hist_max_d: int = 16) -> list[int]:
    """
    The coefficients c of the joint-value tests at dimension q: every c in 1..q-1 when q is at
    most hist_max_d, the residues of LARGE_D_COEFFS otherwise, and none at q = 2 (there
    D_i + D_j != 0 is the exclusive or of two columns, fixed by their rates and joint rate).
    """
    if d <= 2:
        return []
    if d <= hist_max_d:
        return list(range(1, d))
    return sorted({c % d for c in LARGE_D_COEFFS})


class StatsAccumulator:
    """
    Counts, over shots, how often each column (detectors, then observables) is non-zero, how
    often each pair of columns is non-zero together, at small q the histogram of each column's
    value, and for q > 2 how often D_i + c D_j != 0 (mod q) for each pair i < j and each
    coefficient c of `linear_coeffs`.

    The last counts see the joint values: a sampler that negates some columns, or mixes up which
    values occur together, keeps every rate, joint rate and (for symmetric noise) histogram but
    changes them. They are counted from the shots where both columns are non-zero, as

        #{D_i + c D_j != 0} = nz_i + nz_j - joint_ij - A_j(c) + B_ij(c) - E_ij(c),

    with A_j(c) = #{D_j != 0, c D_j = 0}, B_ij(c) = #{D_i != 0, D_j != 0, c D_j = 0} and
    E_ij(c) = #{D_i != 0, D_j != 0, D_i + c D_j = 0} (A and B vanish at prime q).

    Args:
        num_detectors (int), num_observables (int), d (int): The shape of the samples.
        pairs (bool): Count pairs and joint values. They cost (D + K)**2 per shot.
        hist_max_d (int): Histograms, and every coefficient c, only when q is at most this.
    """

    def __init__(self, num_detectors: int, num_observables: int, d: int, pairs: bool = True,
                 hist_max_d: int = 16):
        import numpy as np
        self.np = np
        self.num_detectors = num_detectors
        self.num_observables = num_observables
        self.d = d
        n = num_detectors + num_observables
        self.shots = 0
        self.nonzero = np.zeros(n, dtype=np.int64)
        self.pairs = np.zeros((n, n), dtype=np.int64) if pairs else None
        self.hist = np.zeros((n, d), dtype=np.int64) if d <= hist_max_d else None
        self.coeffs = linear_coeffs(d, hist_max_d) if pairs else []
        # A and B count values that c sends to 0, which only exist when c and q share a factor.
        self.zero_divisors = any(math.gcd(c, d) > 1 for c in self.coeffs)
        self.lin_a = np.zeros((len(self.coeffs), n), dtype=np.int64)
        self.lin_be = np.zeros((len(self.coeffs), n * n), dtype=np.int64)

    def add(self, detectors, observables) -> None:
        """Adds samples: integer arrays (shots, D) and (shots, K) with values mod q."""
        np = self.np
        values = np.concatenate([np.asarray(detectors).reshape(len(detectors), -1),
                                 np.asarray(observables).reshape(len(observables), -1)], axis=1)
        values = values.astype(np.int64, copy=False) % self.d
        nz = values != 0
        self.shots += values.shape[0]
        self.nonzero += nz.sum(axis=0)
        if self.pairs is not None:
            for start in range(0, nz.shape[0], 1 << 14):
                block = nz[start:start + (1 << 14)].astype(np.float64)
                self.pairs += np.rint(block.T @ block).astype(np.int64)
        if self.hist is not None:
            n = values.shape[1]
            flat = values + self.d * np.arange(n)[None, :]
            self.hist += np.bincount(flat.ravel(), minlength=n * self.d).reshape(n, self.d)
        if self.coeffs:
            self._add_linear(values, nz)

    def _add_linear(self, values, nz) -> None:
        np = self.np
        d, n = self.d, values.shape[1]
        if self.zero_divisors:
            for k, c in enumerate(self.coeffs):
                self.lin_a[k] += (nz & ((c * values) % d == 0)).sum(axis=0)
        per_shot = nz.sum(axis=1)
        work = per_shot * (per_shot - 1) // 2
        start = 0
        while start < len(values):
            # Shots whose co-firing pairs fit in one block (at least one shot).
            stop = start + max(1, int(np.searchsorted(np.cumsum(work[start:]), _PAIR_BLOCK, side="right")))
            self._add_pairs(values[start:stop], nz[start:stop], n, d)
            start = stop

    def _add_pairs(self, values, nz, n: int, d: int) -> None:
        np = self.np
        rows, cols = np.nonzero(nz)                  # row by row, columns in increasing order
        if len(rows) < 2:
            return
        ends = np.cumsum(np.bincount(rows, minlength=len(values)))[rows]
        later = ends - np.arange(len(rows)) - 1       # entries after each one in its shot
        total = int(later.sum())
        if total == 0:
            return
        first = np.repeat(np.arange(len(rows)), later)
        second = first + 1 + np.arange(total) - np.repeat(np.cumsum(later) - later, later)
        a = values[rows[first], cols[first]]
        b = values[rows[first], cols[second]]
        index = cols[first] * n + cols[second]
        for k, c in enumerate(self.coeffs):
            cb = (c * b) % d
            if self.zero_divisors:
                self.lin_be[k] += np.bincount(index[cb == 0], minlength=n * n)
            self.lin_be[k] -= np.bincount(index[(a + cb) % d == 0], minlength=n * n)

    def to_dict(self) -> dict:
        np = self.np
        out = {"shots": int(self.shots), "d": self.d, "num_detectors": self.num_detectors,
               "num_observables": self.num_observables, "nonzero": self.nonzero.tolist()}
        if self.pairs is not None:
            iu = np.triu_indices(len(self.nonzero), k=1)
            out["pairs"] = self.pairs[iu].tolist()
            if self.coeffs:
                n = len(self.nonzero)
                i, j = iu
                base = self.nonzero[i] + self.nonzero[j] - self.pairs[iu]
                out["coeffs"] = self.coeffs
                out["linear"] = [(base - self.lin_a[k][j] + self.lin_be[k].reshape(n, n)[iu]).tolist()
                                 for k in range(len(self.coeffs))]
        if self.hist is not None:
            out["hist"] = self.hist.tolist()
        return out


def _z(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-proportion z-score of k1 / n1 against k2 / n2 (0 when both are 0 or 1, or a side has no shots)."""
    if n1 <= 0 or n2 <= 0:
        return 0.0
    p = (k1 + k2) / (n1 + n2)
    var = p * (1 - p) * (1 / n1 + 1 / n2)
    if var <= 0:
        return 0.0
    return (k1 / n1 - k2 / n2) / math.sqrt(var)


def z_threshold(tests: int, alpha: float = 1e-3) -> float:
    """|z| above which one of `tests` two-sided tests fails at family-wise level alpha (Bonferroni)."""
    return statistics.NormalDist().inv_cdf(1 - alpha / (2 * max(tests, 1)))


# A true difference of (threshold + DETECT_Z) x resolution in a rate near the median rate is
# found by its own test with probability about 97.5%.
DETECT_Z = 1.96


def detectable(threshold: float, resolution: float) -> float:
    """The difference in a rate near the median rate that one test detects with probability about 97.5%."""
    return (threshold + DETECT_Z) * resolution


def _pair_names(n: int):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def compare_stats(a: dict, b: dict, alpha: float = 1e-3) -> dict:
    """
    Compares two `StatsAccumulator.to_dict` results of the same circuit by two-proportion
    z-tests:

    - columns: every column's non-zero rate (columns non-zero on at least one side);
    - pairs: every pair's joint non-zero rate (pairs non-zero together on at least one side);
    - values: for 2 < q <= 16, every non-zero value of every column (at q = 2 the value 1 is the
      non-zero rate, already tested);
    - linear: for q > 2, the rate of D_i + c D_j != 0 for every tested pair and every stored c
      (a pair that is never non-zero together on either side is left out: there the rate
      follows from the column counts).

    The verdict is "agree" when no |z| passes the Bonferroni threshold for all the tests at
    family-wise level `alpha`.

    Returns:
        dict: The verdict, the number of tests (and by kind), the threshold, the largest |z| and
            where, the mean z**2 (near 1 when the two agree), `resolution` (the standard error of
            the difference of a rate at the median rate of the tested columns) and `detectable`:
            (threshold + 1.96) x resolution, the difference of a rate near the median rate that
            one test detects with probability about 97.5%.
    """
    if (a["num_detectors"], a["num_observables"], a["d"]) != (b["num_detectors"], b["num_observables"], b["d"]):
        raise ValueError("the two statistics are of different circuits")
    n1, n2 = a["shots"], b["shots"]
    zs = []
    kinds = {"columns": 0, "pairs": 0, "values": 0, "linear": 0}

    def test(kind, k1, k2, where):
        kinds[kind] += 1
        zs.append((_z(k1, n1, k2, n2), where))

    tested_cols = []
    for i, (k1, k2) in enumerate(zip(a["nonzero"], b["nonzero"])):
        if k1 or k2:
            tested_cols.append((k1, k2))
            test("columns", k1, k2, f"col{i}")
    names = _pair_names(len(a["nonzero"]))
    tested_pairs = []
    if "pairs" in a and "pairs" in b:
        for p, (k1, k2) in enumerate(zip(a["pairs"], b["pairs"])):
            if k1 or k2:
                tested_pairs.append(p)
                i, j = names[p]
                test("pairs", k1, k2, f"col{i}&col{j}")
    if "hist" in a and "hist" in b and a["d"] > 2:
        for i, (r1, r2) in enumerate(zip(a["hist"], b["hist"])):
            for v, (k1, k2) in enumerate(zip(r1, r2)):
                if v and (k1 or k2):
                    test("values", k1, k2, f"col{i}={v}")
    if "linear" in a and "linear" in b and a.get("coeffs") == b.get("coeffs"):
        for c, l1, l2 in zip(a["coeffs"], a["linear"], b["linear"]):
            for p in tested_pairs:
                i, j = names[p]
                test("linear", l1[p], l2[p], f"col{i}+{c}*col{j}")
    m = len(zs)
    threshold = z_threshold(m, alpha)
    worst = max(zs, key=lambda t: abs(t[0])) if zs else (0.0, "")
    rates = sorted((k1 + k2) / (n1 + n2) for k1, k2 in tested_cols) if n1 + n2 else []
    p = rates[len(rates) // 2] if rates else 0.0
    resolution = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)) if p and n1 and n2 else 0.0
    return {
        "verdict": "agree" if abs(worst[0]) <= threshold else "differ",
        "tests": m,
        "tests_by_kind": kinds,
        "alpha": alpha,
        "threshold": threshold,
        "max_abs_z": abs(worst[0]),
        "where": worst[1],
        "failures": sum(1 for z, _ in zs if abs(z) > threshold),
        "mean_z2": sum(z * z for z, _ in zs) / m if m else 0.0,
        "shots": [n1, n2],
        "median_rate": p,
        "resolution": resolution,
        "detectable": detectable(threshold, resolution),
    }


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson score interval of a proportion k / n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def compare_rates(k1: int, n1: int, k2: int, n2: int) -> dict:
    """Two logical error rates, their 95% intervals and the z-score of their difference."""
    return {"rate": [k1 / n1 if n1 else 0.0, k2 / n2 if n2 else 0.0],
            "interval": [wilson(k1, n1), wilson(k2, n2)],
            "z": _z(k1, n1, k2, n2) if n1 and n2 else 0.0}


def fit_exponent(xs, ys) -> float | None:
    """Least-squares slope of log y against log x (None for fewer than two usable points)."""
    pts = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if x and y and x > 0 and y > 0]
    if len(pts) < 2:
        return None
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    if sxx == 0:
        return None
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / sxx


# --------------------------------------------------------------------------------------------
# Adapter side


def _protocol_stream():
    """A private copy of stdout for the protocol; fd 1 then points at stderr."""
    sys.stdout.flush()
    fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(fd, "w", buffering=1)


def load_average() -> tuple[float, float, float] | None:
    if not hasattr(os, "getloadavg"):
        return None
    try:
        return os.getloadavg()
    except OSError:
        return None


def machine_info() -> dict:
    """CPU model, core count, load and Python of this machine."""
    cpu = platform.processor() or ""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    mem = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    mem = int(line.split()[1]) // 1024
                    break
    except OSError:
        pass
    return {"cpu": cpu, "cores": os.cpu_count(), "load": load_average(), "memory_mb": mem,
            "python": platform.python_version(), "platform": platform.platform()}


def installed_commit(dist: str) -> str | None:
    """
    The git commit an installed distribution was built from (the first 12 digits), as pip records
    it in direct_url.json for an install from a git URL; None for any other install.
    """
    from importlib.metadata import PackageNotFoundError, distribution
    try:
        url = json.loads(distribution(dist).read_text("direct_url.json") or "{}")
    except (PackageNotFoundError, ValueError):
        return None
    commit = url.get("vcs_info", {}).get("commit_id")
    return commit[:12] if commit else None


def exchange_path(name: str) -> str | None:
    """
    A file of the runner's exchange directory (COMPARE_EXCHANGE), through which one adapter can
    leave a file for another tool's adapter in a later job; None when the runner set none.
    """
    root = os.environ.get("COMPARE_EXCHANGE")
    return os.path.join(root, name) if root else None


def decomposed_dem_path(stim_text: str) -> str | None:
    """Where the stim adapter leaves stim's decomposed DEM of a circuit, by the circuit's stim text."""
    import hashlib
    return exchange_path(hashlib.sha256(stim_text.encode()).hexdigest()[:20] + ".decomposed.dem")


def serve(tool: str, versions: Callable[[], dict] | dict, steps: dict) -> None:
    """
    Runs one job from stdin and reports on stdout (see the module docstring).

    Args:
        tool (str): The tool's name.
        versions: The versions of the tool and its dependencies, or a function returning them.
        steps (dict[str, Step]): The steps this adapter implements.
    """
    out = _protocol_stream()

    def emit(obj):
        out.write(json.dumps(obj) + "\n")
        out.flush()

    job = json.loads(sys.stdin.read())
    from circuits import Spec
    spec = Spec.from_dict(job["spec"])
    settings = Settings.from_dict(job.get("settings", {}))
    skip = set(job.get("skip", []))
    try:
        info = versions() if callable(versions) else dict(versions)
    except Exception as e:   # a version lookup must not stop the job
        info = {"error": repr(e)}
    emit({"event": "hello", "protocol": PROTOCOL, "tool": tool, "versions": info, "pid": os.getpid(),
          "threads": settings.threads, "machine": machine_info()})
    failed = set(skip)
    ctx = None
    for name in job["steps"]:
        if name in skip:
            continue
        emit({"event": "start", "step": name})
        record = {"event": "result", "step": name}
        step = steps.get(name)
        if step is None:
            record.update(status="not supported", reason=f"{tool} has no equivalent of this step")
        elif failed & set(step.needs):
            record.update(status="blocked", reason="needs " + ", ".join(sorted(failed & set(step.needs))))
        else:
            t0 = time.perf_counter()
            try:
                if ctx is None:
                    ctx = Context(spec, settings)
                result = step.run(ctx) or {}
                record.update(status="ok", **result)
                record.update(summarize(result.get("values", [])))
            except NotSupported as e:
                record.update(status="not supported", reason=str(e))
            except Refused as e:
                record.update(status="refused", reason=str(e))
            except MemoryError as e:
                record.update(status="memory", reason=repr(e))
            except Exception as e:
                tb = traceback.format_exc().strip().splitlines()
                record.update(status="error", reason=f"{type(e).__name__}: {e}"[:500],
                              traceback=tb[-6:])
            record["wall"] = time.perf_counter() - t0
        record["rss_mb"] = peak_rss_mb()
        if record["status"] != "ok":
            failed.add(name)
        emit(record)
    emit({"event": "done"})
