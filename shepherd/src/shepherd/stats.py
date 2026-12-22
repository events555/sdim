"""
stats.py -- sampling statistics and the JSONL results file.

Every finished batch is appended to the results file as one JSON object on its own line:

    {"strong_id": "...", "decoder": "...", "json_metadata": {...},
     "shots": 1024, "errors": 3, "discards": 0, "seconds": 0.41}

A row also has "decoder_settings" when the decoder has settings: the settings as they resolved
for the task's model (for "union_find" and "pymatching", `edges` is there as "lines" or
"generators", never "auto"). Rows written before that key existed read back without it. The
settings of a task with T gates and correction="exact" (see task.py) also hold "correction":
"exact", so a row says how it was decoded; first-order rows hold no such entry. Rows
of one strong_id whose settings differ are refused with a ValueError when they are summed.
A setting that changes no prediction does not count as a difference: a decoder names those in
`Decoder.settings_without_effect_on_predictions` (for "union_find", `max_cluster_cells`). Such
a setting is still written into every row, and the sum keeps the value of its first row. A row
whose decoder has such settings also names them, as "settings_without_effect":
["max_cluster_cells"] next to "decoder_settings", so that a file written for a custom decoder
name sums in a process that has not seen that decoder. Rows of other decoders have no such key.
A process that knows the decoder (it is registered, or `collect` was given it) ignores the names
in the rows and uses only the ones the decoder declares, so a row cannot excuse a setting that
changes predictions by naming it.

A row has "sparse_path_shots" when it is not zero: the number of sampled shots of the batch
that the decoder solved on its sparse path (for "union_find", shots with a cluster above
`max_cluster_cells`). Rows without the key read back as zero.

A row written by the fault-count mode of `collect` (see collect.py) also has "fault_count": the
window kmin .. kmax of fault counts K, the exact P(K < kmin) as "below" and P(K > kmax) as
"tail", and per-k columns over the window: "k", "probabilities" (the exact P(K = k)), "shots",
"errors", "discards", "rates" (f_k, the failure rate among kept shots) and "rate_errors". It
closes with the stratified "estimate", its "standard_error", "zero_failure_bound",
"upper_bound", "unsampled" and "kept_probability" (see `sdim.fault_count.estimate_from_counts`).
The columns and these numbers describe the shots of the row itself. Summing rows adds the
counts per k and computes them again from the sums, so a task's totals carry the estimate of
all its shots. The top-level "shots", "errors" and "discards" of such a row are the sums over
its strata. Rows without the key read back as direct-sampling rows, and the two kinds are
never summed together.

Rows with the same strong_id are summed to get a task's totals, so a file can be appended to by
any number of runs, and resuming a run is just reading the file back. Calls of `collect` in one
process may also write to one file at the same time (see `_open_results`). Two processes must not.
"""

from __future__ import annotations

import json
import math
import os
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np


def same_settings(a: Any, b: Any, ignore: Iterable[str] = ()) -> bool:
    """
    Whether two decoder settings are equal once both have been through JSON. Settings read
    back from a results file have lists for tuples and strings for integer keys, so they are
    compared in that form with the settings a decoder reports in Python.

    Args:
        a, b: The settings, normally dicts.
        ignore: Names of settings that are left out of both sides before comparing, when
            both are dicts: the settings that change no prediction.
    """
    a = json.loads(json.dumps(a, sort_keys=True))
    b = json.loads(json.dumps(b, sort_keys=True))
    ignore = set(ignore)
    if ignore and isinstance(a, dict) and isinstance(b, dict):
        a = {k: v for k, v in a.items() if k not in ignore}
        b = {k: v for k, v in b.items() if k not in ignore}
    return a == b


# Decoder name -> settings that change no prediction, for names that are not in the registry
# (`collect` records its custom decoders here before it reads a results file).
_settings_without_effect: dict[str, tuple[str, ...]] = {}


def note_settings_without_effect(decoder_name: str, names: Iterable[str]) -> None:
    """Records the settings of a decoder given by name that change no prediction."""
    _settings_without_effect[decoder_name] = tuple(names)


def known_settings_without_effect(decoder_name: str) -> tuple[str, ...] | None:
    """
    The settings of the named decoder that change no prediction, as this process knows them:
    what was recorded with `note_settings_without_effect`, else
    `settings_without_effect_on_predictions` of the registered decoder class. None for a name
    that is neither, so the caller can tell "none" from "not known".
    """
    if decoder_name in _settings_without_effect:
        return _settings_without_effect[decoder_name]
    from shepherd.decoder import Decoder
    try:
        return tuple(Decoder.lookup(decoder_name).settings_without_effect_on_predictions)
    except (KeyError, ImportError, RuntimeError):
        return None


def settings_without_effect(decoder_name: str) -> tuple[str, ...]:
    """
    The settings of the named decoder that change no prediction: `known_settings_without_effect`,
    or none for a name this process does not know.
    """
    return known_settings_without_effect(decoder_name) or ()


@dataclass
class FaultCountStats:
    """
    Per-k counts of a task sampled by fault count, on the window kmin .. kmax.

    Entry k - kmin of each array belongs to the shots drawn with exactly k
    fault-count mechanisms firing (`CompiledDemSampler.sample_with_fault_count`).
    The estimate and its error bars are computed from the counts by
    `sdim.fault_count.estimate_from_counts`, the estimator that
    `stratified_logical_error_rate` uses, so rows can be summed and the
    estimate follows the sums.

    Attributes:
        kmin: Smallest fault count of the window.
        probabilities: The exact P(K = k), float64.
        shots: Shots drawn per k, discarded ones included, int64.
        errors: Kept shots the decoder got wrong, per k, int64.
        discards: Shots discarded by post-selection, per k, int64.
        below: P(K < kmin), exact.
        tail: P(K > kmax), exact.
        exact_zero: True when the model has no mechanism that fires in every
            shot. Every K = 0 shot is then the zero shot, so when the window
            starts at 0 one shot gives f_0 exactly, and `collect` draws only one.
    """

    kmin: int
    probabilities: np.ndarray
    shots: np.ndarray
    errors: np.ndarray
    discards: np.ndarray
    below: float = 0.0
    tail: float = 0.0
    exact_zero: bool = False

    @classmethod
    def empty(cls, kmin: int, probabilities, below: float, tail: float, exact_zero: bool) -> FaultCountStats:
        """Zero counts on a window whose P(K = k) are `probabilities`."""
        probabilities = np.asarray(probabilities, dtype=np.float64)
        zeros = np.zeros(probabilities.shape[0], dtype=np.int64)
        return cls(int(kmin), probabilities, zeros, zeros.copy(), zeros.copy(), float(below), float(tail),
                   bool(exact_zero))

    @property
    def kmax(self) -> int:
        """Largest fault count of the window."""
        return self.kmin + len(self.probabilities) - 1

    def __add__(self, other: FaultCountStats) -> FaultCountStats:
        """
        Sums the counts per k. Two different windows give their union, which
        must have no gap: the P(K = k) of a gap is not known. The tails are
        those of the union.

        Raises:
            ValueError: If the windows leave a gap, or give different
                P(K = k) for one k, or disagree on `exact_zero`.
        """
        lo, hi = min(self.kmin, other.kmin), max(self.kmax, other.kmax)
        if max(self.kmin, other.kmin) > min(self.kmax, other.kmax) + 1:
            raise ValueError(f"cannot add fault-count windows {self.kmin}..{self.kmax} and "
                             f"{other.kmin}..{other.kmax}: the counts between them have no probabilities")
        if self.exact_zero != other.exact_zero:
            raise ValueError("cannot add fault-count rows that disagree on whether K = 0 is exact")
        n = hi - lo + 1
        probabilities = np.full(n, np.nan)
        out = [np.zeros(n, dtype=np.int64) for _ in range(3)]
        for part in (self, other):
            at = slice(part.kmin - lo, part.kmax - lo + 1)
            known = ~np.isnan(probabilities[at])
            if not np.allclose(probabilities[at][known], part.probabilities[known], rtol=1e-9, atol=0.0):
                raise ValueError("cannot add fault-count rows with different P(K = k): they are different models")
            probabilities[at] = part.probabilities
            for total, counts in zip(out, (part.shots, part.errors, part.discards)):
                total[at] += counts
        below = self.below if self.kmin == lo else other.below
        tail = self.tail if self.kmax == hi else other.tail
        return FaultCountStats(lo, probabilities, *out, below, tail, self.exact_zero or other.exact_zero)

    def estimate(self):
        """The stratified estimate of these counts, as a `sdim.fault_count.FaultCountEstimate`."""
        from sdim.fault_count import estimate_from_counts
        return estimate_from_counts(self.probabilities, self.shots, self.errors, self.discards, kmin=self.kmin,
                                    below=self.below, tail=self.tail, exact_zero=self.exact_zero)

    def to_row(self) -> dict:
        """The "fault_count" object of a results row: the counts, then what they give."""
        e = self.estimate()
        return {
            "kmin": self.kmin, "kmax": self.kmax, "below": self.below, "tail": self.tail,
            "exact_zero": self.exact_zero,
            "k": list(range(self.kmin, self.kmax + 1)),
            "probabilities": self.probabilities.tolist(),
            "shots": self.shots.tolist(), "errors": self.errors.tolist(), "discards": self.discards.tolist(),
            "rates": e.rates.tolist(), "rate_errors": e.rate_errors.tolist(),
            "estimate": _json_float(e.estimate), "standard_error": _json_float(e.standard_error),
            "zero_failure_bound": _json_float(e.zero_failure_bound),
            "upper_bound": _json_float(e.upper_bound), "unsampled": e.unsampled,
            "kept_probability": e.kept_probability,
        }

    @classmethod
    def from_row(cls, row: dict) -> FaultCountStats:
        """Reads the counts of a "fault_count" object back. What they give is computed again, not read."""
        probabilities = np.asarray(row["probabilities"], dtype=np.float64)
        n = probabilities.shape[0]
        if int(row["kmax"]) - int(row["kmin"]) + 1 != n:
            raise ValueError("fault_count window and columns have different lengths")
        counts = [np.asarray(row[key], dtype=np.int64).reshape(-1) for key in ("shots", "errors", "discards")]
        if any(c.shape != (n,) for c in counts):
            raise ValueError("fault_count columns have different lengths")
        return cls(int(row["kmin"]), probabilities, *counts, float(row.get("below", 0.0)),
                   float(row.get("tail", 0.0)), bool(row.get("exact_zero", False)))


def _json_float(x: float) -> float | None:
    """x, or None for NaN, which JSON cannot hold."""
    return None if math.isnan(x) else x


@dataclass
class AnonTaskStats:
    """Counts with no task attached, as a worker returns them for one batch."""

    shots: int = 0
    errors: int = 0      # kept shots where the decoder got an observable wrong
    discards: int = 0    # shots rejected by postselection
    seconds: float = 0.0
    sparse_path_shots: int = 0   # kept shots the decoder solved on its sparse path
    # Per-k counts of a batch drawn by fault count, or None for direct sampling.
    fault_count: FaultCountStats | None = None

    def __add__(self, other: AnonTaskStats) -> AnonTaskStats:
        return AnonTaskStats(self.shots + other.shots, self.errors + other.errors,
                             self.discards + other.discards, self.seconds + other.seconds,
                             self.sparse_path_shots + other.sparse_path_shots,
                             _add_fault_counts(self.fault_count, other.fault_count))


def _add_fault_counts(a: FaultCountStats | None, b: FaultCountStats | None) -> FaultCountStats | None:
    """The sum of two rows' per-k counts. A direct-sampling row and a fault-count row do not add."""
    if a is None and b is None:
        return None
    if a is None or b is None:
        raise ValueError("cannot add a direct-sampling row and a fault-count row: their shots are drawn from "
                         "different laws")
    return a + b


@dataclass
class TaskStats:
    """Totals for one task."""

    strong_id: str
    decoder: str
    json_metadata: Any = None
    shots: int = 0
    errors: int = 0
    discards: int = 0
    seconds: float = 0.0
    # The decoder's settings as resolved for this task's model, or None when it has none.
    decoder_settings: dict | None = None
    # Kept shots the decoder solved on its sparse path (see the module docstring).
    sparse_path_shots: int = 0
    # Names of the decoder's settings that change no prediction, as the row was written with
    # them (see the module docstring), or () for rows that name none.
    settings_without_effect: tuple[str, ...] = ()
    # Per-k counts when the task was sampled by fault count, else None.
    fault_count: FaultCountStats | None = None

    def __add__(self, other: TaskStats | AnonTaskStats) -> TaskStats:
        return self._plus(other, known_settings_without_effect(self.decoder))

    def _plus(self, other: TaskStats | AnonTaskStats, known: tuple[str, ...] | None) -> TaskStats:
        """The sum, for a decoder whose settings `known` change no prediction (None: not known)."""
        if isinstance(other, TaskStats) and other.strong_id != self.strong_id:
            raise ValueError(f"cannot add stats of different tasks ({self.strong_id[:12]}... and "
                             f"{other.strong_id[:12]}...)")
        theirs = getattr(other, "decoder_settings", None)
        their_names = tuple(getattr(other, "settings_without_effect", ()))
        # The names a row carries only stand in for a decoder this process does not know. When
        # it knows the decoder, its class decides, so a row cannot excuse a setting (say
        # `edges`) by naming it.
        ignore = set(known) if known is not None else set(self.settings_without_effect) | set(their_names)
        if self.decoder_settings and theirs and not same_settings(self.decoder_settings, theirs, ignore):
            raise ValueError(f"cannot add stats of task {self.strong_id[:12]}... decoded with different "
                             f"decoder settings ({self.decoder_settings} and {theirs}): they are "
                             f"different decoders")
        return TaskStats(self.strong_id, self.decoder, self.json_metadata,
                         self.shots + other.shots, self.errors + other.errors,
                         self.discards + other.discards, self.seconds + other.seconds,
                         self.decoder_settings or theirs,
                         self.sparse_path_shots + getattr(other, "sparse_path_shots", 0),
                         self.settings_without_effect or their_names,
                         _add_fault_counts(self.fault_count, getattr(other, "fault_count", None)))

    @property
    def kept(self) -> int:
        """Shots that survived postselection."""
        return self.shots - self.discards

    @property
    def sampling(self) -> str:
        """How the shots were drawn: "direct" or "fault_count"."""
        return "direct" if self.fault_count is None else "fault_count"

    @property
    def logical_error_rate(self) -> float:
        """
        Errors per kept shot (nan if no shot was kept). For a task sampled by fault count, the
        stratified estimate of the rate among kept shots instead, since its shots are not drawn
        from the law of a plain shot.
        """
        if self.fault_count is not None:
            return self.fault_count.estimate().estimate if self.kept else math.nan
        return self.errors / self.kept if self.kept else math.nan

    @property
    def discard_rate(self) -> float:
        """
        Discarded shots per shot. For a task sampled by fault count, the stratified estimate
        1 - `kept_probability` instead.
        """
        if self.fault_count is not None:
            return 1.0 - self.fault_count.estimate().kept_probability if self.shots else math.nan
        return self.discards / self.shots if self.shots else math.nan

    def effective_counts(self) -> tuple[float, float]:
        """
        Kept shots and errors of direct sampling that carry the information of these counts.

        For direct sampling, `kept` and `errors`. For a task sampled by fault count the raw
        counts follow the split of shots among the strata, not the law of a shot, so their ratio
        is not an error rate. Instead, with r the stratified estimate and s its standard error,
        n = r (1 - r) / s**2 (the shots whose binomial error at rate r is s) and e = r n, so that
        e / n = r and e = r**2 (1 - r) / s**2, about 1 / (relative standard error)**2. When no
        kept shot failed (r = 0, s = 0), e = 0 and n = 3 / `zero_failure_bound`, the shots whose
        rule-of-three bound equals the stratified one. When s = 0 for another reason (every
        sampled stratum always or never fails), or no bound is available, n is the raw kept
        count and e = r n. With no kept shot, (0, 0).

        Returns:
            (n, e) as floats.
        """
        if self.fault_count is None:
            return float(self.kept), float(self.errors)
        if not self.shots:
            return 0.0, 0.0
        e = self.fault_count.estimate()
        rate, se = e.estimate, e.standard_error
        if math.isnan(rate):
            return 0.0, 0.0
        if se > 0.0 and 0.0 < rate < 1.0:
            n = rate * (1.0 - rate) / (se * se)
            return n, rate * n
        if rate == 0.0 and e.zero_failure_bound > 0.0:
            return 3.0 / e.zero_failure_bound, 0.0
        return float(self.kept), rate * self.kept

    def error_rate_interval(self, z: float = 1.96) -> tuple[float, float]:
        """
        Wilson score interval for the logical error rate (z = 1.96 gives about 95%).

        For a task sampled by fault count: from `estimate - z * standard_error` to
        `upper_bound + z * standard_error`, clipped to [0, 1]. The upper end includes the strata
        that were not sampled and the zero-failure bound, which the standard error leaves out.
        """
        if self.fault_count is not None:
            if not self.shots:
                return math.nan, math.nan
            e = self.fault_count.estimate()
            return max(0.0, e.estimate - z * e.standard_error), min(1.0, e.upper_bound + z * e.standard_error)
        return wilson_interval(self.errors, self.kept, z)

    def to_row(self) -> dict:
        # asdict on a copy without the counts, which have a row form of their own.
        row = asdict(replace(self, fault_count=None))
        if self.fault_count is None:
            del row["fault_count"]
        else:
            row["fault_count"] = self.fault_count.to_row()
        if not row["decoder_settings"]:
            del row["decoder_settings"]       # rows of decoders without settings stay as they were
        if not row["sparse_path_shots"]:
            del row["sparse_path_shots"]
        if row["settings_without_effect"]:
            row["settings_without_effect"] = list(row["settings_without_effect"])
        else:
            del row["settings_without_effect"]
        return row

    @classmethod
    def from_row(cls, row: dict) -> TaskStats:
        return cls(strong_id=row["strong_id"], decoder=row["decoder"],
                   json_metadata=row.get("json_metadata"), shots=int(row["shots"]),
                   errors=int(row["errors"]), discards=int(row.get("discards", 0)),
                   seconds=float(row.get("seconds", 0.0)),
                   decoder_settings=row.get("decoder_settings") or None,
                   sparse_path_shots=int(row.get("sparse_path_shots", 0)),
                   settings_without_effect=tuple(row.get("settings_without_effect", ())),
                   fault_count=FaultCountStats.from_row(row["fault_count"]) if "fault_count" in row else None)


def wilson_interval(errors: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial rate; (nan, nan) when trials == 0."""
    if trials <= 0:
        return math.nan, math.nan
    p = errors / trials
    denom = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def merge_stats(stats: Iterable[TaskStats]) -> dict[str, TaskStats]:
    """Sums stats by strong_id, keeping the first-seen order."""
    totals: dict[str, TaskStats] = {}
    for s in stats:
        totals[s.strong_id] = totals[s.strong_id] + s if s.strong_id in totals else s
    return totals


def read_stats_file(path: str | Path) -> dict[str, TaskStats]:
    """
    Reads a results file and returns the totals for each strong_id.

    A last line that does not parse is skipped: it is a row that was being written when a run was
    killed. A bad line anywhere else raises, since that means the file is damaged.
    """
    return _read_rows(path, {})


def _read_rows(path: str | Path, declared: dict[str, tuple[str, ...]]) -> dict[str, TaskStats]:
    """
    `read_stats_file`, given the settings that change no prediction for the decoders in `declared`
    (by name). For the others, `known_settings_without_effect` says it.
    """
    path = Path(path)
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(_parse_row(line))
        except (KeyError, TypeError, ValueError) as e:
            if i == len(lines) - 1:
                break
            raise ValueError(f"{path}:{i + 1}: bad results row: {e}") from None
    totals: dict[str, TaskStats] = {}
    for s in rows:
        if s.strong_id in totals:
            known = declared[s.decoder] if s.decoder in declared else known_settings_without_effect(s.decoder)
            s = totals[s.strong_id]._plus(s, known)
        totals[s.strong_id] = s
    return totals


def _parse_row(line: str | bytes) -> TaskStats:
    return TaskStats.from_row(json.loads(line))


# The results files that calls of `collect` in this process are writing: (path, thread, settings by
# task id, names of the settings without effect by task id). The lock guards it, and the reading and
# writing of the files. It is never held while a decoder runs.
_files_lock = threading.RLock()
_claims: list[tuple[str, int, dict, dict]] = []


def _after_fork_in_child() -> None:
    """A child has only the thread that forked, so the lock and the claims of other threads end here."""
    global _files_lock, _claims
    _files_lock = threading.RLock()
    _claims = [claim for claim in _claims if claim[1] == threading.get_ident()]


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


@contextmanager
def _open_results(path: str | Path, settings: dict[str, dict | None], no_effect: dict[str, tuple[str, ...]],
                  declared: dict[str, tuple[str, ...]]) -> Iterator[dict[str, TaskStats]]:
    """
    Gives the totals in a results file, as `_read_rows` does, and claims the file for one `collect`
    until the block ends.

    Calls of `collect` that nest or overlap in threads may share a file, also for the same task.
    Rows of one task decoded with different settings could not be summed when the file is read, so
    a call is refused when another one is writing such rows.

    Args:
        path: The results file.
        settings: The decoder settings of each task of the call, by strong id.
        no_effect: The names of those that change no prediction, by strong id.
        declared: The same names by decoder, for the rows already in the file.
    """
    file = os.path.normcase(os.path.realpath(path))
    claim = (file, threading.get_ident(), settings, no_effect)
    with _files_lock:
        for other, _, theirs, their_names in _claims:
            for i in settings.keys() & theirs.keys() if other == file else ():
                if settings[i] and theirs[i] and not same_settings(theirs[i], settings[i],
                                                                   set(no_effect[i]) & set(their_names[i])):
                    raise ValueError(f"{path}: another collect in this process is decoding task {i[:12]}... with "
                                     f"settings {theirs[i]}, and this one would decode it with {settings[i]}; use "
                                     f"another results file, or another decoder name")
        rows = _read_rows(path, declared)
        _claims.append(claim)
    try:
        yield rows
    finally:
        with _files_lock:
            _claims[:] = [c for c in _claims if c is not claim]


@dataclass
class StatsWriter:
    """Appends rows to a results file, flushing each one so a killed run loses at most one row."""

    path: Path
    _file: Any = field(default=None, repr=False)

    def __enter__(self) -> StatsWriter:
        self.path = Path(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _files_lock:
            if self.path.exists() and self.path.stat().st_size > 0:
                self._end_last_row()
            self._file = open(self.path, "a", encoding="utf-8", newline="\n")
        return self

    def _end_last_row(self) -> None:
        """
        Makes the file end with a line feed, so that the next row starts a line.

        If an earlier run died mid-row, that partial row is cut off. Its counts were never
        complete, and rows written after it would otherwise hide it mid-file. A last row that only
        lacks its line feed counts when the file is read, so it is kept.
        """
        with open(self.path, "r+b") as f:
            data = f.read()
            if data.endswith(b"\n"):
                return
            start = data.rfind(b"\n") + 1
            try:
                _parse_row(data[start:])
            except (KeyError, TypeError, ValueError):
                f.truncate(start)
            else:
                f.write(b"\n")

    def write(self, stats: TaskStats) -> None:
        row = json.dumps(stats.to_row(), sort_keys=True) + "\n"
        with _files_lock:
            self._file.write(row)
            self._file.flush()

    def __exit__(self, *exc) -> None:
        self._file.close()
