"""
stats.py -- sampling statistics and the JSONL results file.

Every finished batch is appended to the results file as one JSON object on its own line:

    {"strong_id": "...", "decoder": "...", "json_metadata": {...},
     "shots": 1024, "errors": 3, "discards": 0, "seconds": 0.41}

A row also has "decoder_settings" when the decoder has settings: the settings as they resolved
for the task's model (for "union_find" and "pymatching", `edges` is there as "lines" or
"generators", never "auto"). Rows written before that key existed read back without it. Rows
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

Rows with the same strong_id are summed to get a task's totals, so a file can be appended to by
any number of runs, and resuming a run is just reading the file back.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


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
class AnonTaskStats:
    """Counts with no task attached, as a worker returns them for one batch."""

    shots: int = 0
    errors: int = 0      # kept shots where the decoder got an observable wrong
    discards: int = 0    # shots rejected by postselection
    seconds: float = 0.0
    sparse_path_shots: int = 0   # kept shots the decoder solved on its sparse path

    def __add__(self, other: AnonTaskStats) -> AnonTaskStats:
        return AnonTaskStats(self.shots + other.shots, self.errors + other.errors,
                             self.discards + other.discards, self.seconds + other.seconds,
                             self.sparse_path_shots + other.sparse_path_shots)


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

    def __add__(self, other: TaskStats | AnonTaskStats) -> TaskStats:
        if isinstance(other, TaskStats) and other.strong_id != self.strong_id:
            raise ValueError(f"cannot add stats of different tasks ({self.strong_id[:12]}... and "
                             f"{other.strong_id[:12]}...)")
        theirs = getattr(other, "decoder_settings", None)
        their_names = tuple(getattr(other, "settings_without_effect", ()))
        # The names a row carries only stand in for a decoder this process does not know. When
        # it knows the decoder, its class decides, so a row cannot excuse a setting (say
        # `edges`) by naming it.
        known = known_settings_without_effect(self.decoder)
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
                         self.settings_without_effect or their_names)

    @property
    def kept(self) -> int:
        """Shots that survived postselection."""
        return self.shots - self.discards

    @property
    def logical_error_rate(self) -> float:
        """Errors per kept shot (nan if no shot was kept)."""
        return self.errors / self.kept if self.kept else math.nan

    @property
    def discard_rate(self) -> float:
        return self.discards / self.shots if self.shots else math.nan

    def error_rate_interval(self, z: float = 1.96) -> tuple[float, float]:
        """Wilson score interval for the logical error rate (z = 1.96 gives about 95%)."""
        return wilson_interval(self.errors, self.kept, z)

    def to_row(self) -> dict:
        row = asdict(self)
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
                   settings_without_effect=tuple(row.get("settings_without_effect", ())))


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
    path = Path(path)
    if not path.exists():
        return {}
    lines = path.read_text().splitlines()
    rows = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(TaskStats.from_row(json.loads(line)))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            if i == len(lines) - 1:
                break
            raise ValueError(f"{path}:{i + 1}: bad results row: {e}") from None
    return merge_stats(rows)


@dataclass
class StatsWriter:
    """Appends rows to a results file, flushing each one so a killed run loses at most one row."""

    path: Path
    _file: Any = field(default=None, repr=False)

    def __enter__(self) -> StatsWriter:
        self.path = Path(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # If an earlier run died mid-row, cut that partial row off before appending. Its counts
        # were never complete, and rows written after it would otherwise hide it mid-file.
        if self.path.exists() and self.path.stat().st_size > 0:
            with open(self.path, "r+b") as f:
                data = f.read()
                if not data.endswith(b"\n"):
                    f.truncate(data.rfind(b"\n") + 1)
        self._file = open(self.path, "a")
        return self

    def write(self, stats: TaskStats) -> None:
        self._file.write(json.dumps(stats.to_row(), sort_keys=True) + "\n")
        self._file.flush()

    def __exit__(self, *exc) -> None:
        self._file.close()
