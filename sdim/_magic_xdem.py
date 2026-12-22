"""
xtim's xdem files at q = 2: reading, the law of a set of lines, and writing (section 23 of `sdim/tableau/MAGIC.md`).

An xdem file (xtim's `docs/xdem.md`, sections 1 and 2) is a Stim DEM whose lines may carry, besides
their flips, an X string (`x`) and pi/4 rotations about axes (`rot`, `late`), with a header and one
line per axis. `read_xdem(text)` reads one, or a plain Stim DEM, into an `XdemModel`. Its `law(lines)`
is the exact law of the detectors and observables when exactly those lines fire, computed from the
file alone by Theorem 19.1 of the note: the composite of the lines in file order (23.3), the odd
axes, the coin space and the offset with its solve over the odd axes. Every set of fired lines has
a uniform law on a coset.
"""

from __future__ import annotations

import itertools
import math
import operator
import os
import re
from array import array
from dataclasses import dataclass, field, fields
from functools import partial
from io import BytesIO, StringIO, TextIOWrapper
from typing import NamedTuple

import numpy as np

from ._backend import _native

__all__ = ["XdemModel", "XdemLaw", "XdemAxis", "XdemLine", "read_xdem", "read_provenance"]


class XdemError(ValueError):
    """A file that is not an xdem file, with the cause and the line."""


@dataclass
class XdemAxis:
    """One axis: (-1)**sign Z[img | gauge | hidden], each a set of indices."""

    sign: int
    img: frozenset
    gauge: frozenset
    hidden: frozenset


@dataclass
class XdemLine:
    """
    One error line: with probability p, flips `targets`, X on the axes in `x`, and pi/4 rotations.

    `rot` and `late` map an axis to +1 or -1: the rotation exp(+-i pi Zhat / 4) generated before
    and after t_c. `targets` are readout indices: detector j is j, observable k is D + k.
    """

    p: float
    targets: frozenset
    x: frozenset = frozenset()
    rot: dict = field(default_factory=dict)
    late: dict = field(default_factory=dict)

    def exponent(self, a: int) -> int:
        """E_a = rot + late, mod 4."""
        return (self.rot.get(a, 0) + self.late.get(a, 0)) % 4


def _stored_rotations(rotations: dict, index) -> dict:
    # A shallow copy can still contain a mutable scalar, e.g. a 0-d array.
    result = {}
    for axis, sign in rotations.items():
        axis = index(axis)
        if sign == 1:
            value = 1
        elif sign == -1:
            value = -1
        else:
            raise XdemError(f"xdem: constructed rotation on Q{axis} must have sign +1 or -1")
        if result.setdefault(axis, value) != value:
            raise XdemError(f"xdem: conflicting constructed rotation signs on Q{axis}")
    return result


def _all_ints(values: frozenset) -> bool:
    for value in values:
        if type(value) is not int:
            return False
    return True


def _stored_line(line: XdemLine, p: float, reader: "_Reader", line_type=XdemLine) -> XdemLine:
    # A constructor or assignment hook can retain its receiver. Keep the copy private.
    stored = object.__new__(line_type)
    object.__setattr__(stored, "p", p)
    object.__setattr__(stored, "targets", reader._index_set(line.targets))
    object.__setattr__(stored, "x", reader._index_set(line.x))
    object.__setattr__(stored, "rot", _stored_rotations(line.rot, reader._index))
    object.__setattr__(stored, "late", _stored_rotations(line.late, reader._index))
    return stored


class XdemLaw(NamedTuple):
    """
    xtim's `XdemLaw`: the law of one set of fired lines, as bit vectors over the detectors then the observables.

    Attributes:
        offset (np.ndarray): uint8 [D + O], reduced modulo the coins.
        coins (np.ndarray): uint8 [dim, D + O], a basis of the coin space in reduced row echelon form,
            each row's lowest set column its pivot.
        acceptance (float): The probability that every detector of `postselect` is 0 (1 without).
        observable_marginals (np.ndarray): Pr(L_k = 1 | accepted), NaN when the acceptance is 0.
        p_observables_all_zero (float): Pr(every observable is 0 | accepted), NaN when the acceptance is 0.
    """

    offset: np.ndarray
    coins: np.ndarray
    acceptance: float
    observable_marginals: np.ndarray
    p_observables_all_zero: float


def _ordinary_lines(lines):
    for line in lines:
        if type(line) is not XdemLine:
            return False
    return True


# ------------------------------------------------------------------------------ F_2 helpers on int bitsets
def _reduce_into(basis: dict, v: int) -> int:
    """v reduced by a reduced basis {pivot bit: row} (each pivot set in its own row only): zero on every pivot."""
    for pivot, row in basis.items():
        if v & pivot:
            v ^= row
    return v


def _insert(basis: dict, v: int) -> bool:
    """Adds v to the basis if it is independent; returns whether it was."""
    v = _reduce_into(basis, v)
    if not v:
        return False
    low = v & -v
    # keep the basis reduced: clear the new pivot from the other rows
    for p, row in list(basis.items()):
        if row & low:
            basis[p] = row ^ v
    basis[low] = v
    return True


def _rref_bits(rows) -> list:
    basis: dict = {}
    for v in rows:
        _insert(basis, v)
    return [basis[p] for p in sorted(basis)]


def _bits(indices) -> int:
    v = 0
    for i in indices:
        # A NumPy shift count would limit the result to the scalar's width.
        v |= 1 << operator.index(i)
    return v


class _CompactColumns(tuple):
    """Mark columns from the compact reader without revisiting the model during admission."""

    __slots__ = ()


class _LineTable:
    """
    The error lines of a `sampler_only` load, as a read-only sequence of `XdemLine`.

    The probabilities and targets of every line are flat arrays (targets in CSR form, sorted per
    line). Only the lines with an `x`, `rot` or `late` field are kept as objects, which the native
    reader's table makes when first asked for one. Indexing returns a detached `XdemLine` for both
    kinds of line.
    """

    __slots__ = ("_p", "_ptr", "_idx", "_special", "_unmade")

    def __init__(self, p: np.ndarray, ptr: np.ndarray, idx: np.ndarray, special: dict):
        self._p, self._ptr, self._idx, self._special, self._unmade = p, ptr, idx, special, None

    @classmethod
    def _deferred(cls, p, ptr, idx, make) -> "_LineTable":
        """A table whose `_special` is `make()`, called at the first use."""
        table = object.__new__(cls)
        table._p, table._ptr, table._idx, table._unmade = p, ptr, idx, make
        return table

    def __getattr__(self, name):
        # Only an unfilled slot comes here.
        if name != "_special":
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        make = getattr(self, "_unmade", None)
        if make is not None:
            self._special = make()
            self._unmade = None
        return object.__getattribute__(self, "_special")

    def _fields(self):
        """
        The lines with fields as the reader's arrays (lines, x_ptr, x, rot_ptr, rot, late_ptr,
        late), while no object was made of them; else None. A rotation is 2 * axis + (1 for minus).
        """
        make = getattr(self, "_unmade", None)
        return None if make is None else make.args[4]

    def __getstate__(self):
        # Keep the original slotted pickle layout even though the columns are now private.
        return None, dict(p=self._p, ptr=self._ptr, idx=self._idx, special=self._special)

    def __setstate__(self, state):
        _, columns = state
        self.__init__(**columns)

    @property
    def p(self) -> np.ndarray:
        return self._p.copy()

    @property
    def ptr(self) -> np.ndarray:
        return self._ptr.copy()

    @property
    def idx(self) -> np.ndarray:
        return self._idx.copy()

    @property
    def special(self) -> dict:
        """Detached values, as for indexing the read-only sequence."""
        return {i: self[i] for i in self._special}

    def __len__(self) -> int:
        return len(self._p)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        i = int(i)
        if i < 0:
            i += len(self._p)
        if not 0 <= i < len(self._p):
            raise IndexError(f"line {i} is out of range: the file has {len(self._p)} lines")
        line = self._special.get(i)
        if line is not None:
            return XdemLine(line.p, line.targets, line.x, line.rot.copy(), line.late.copy())
        return XdemLine(float(self._p[i]), frozenset(self._idx[self._ptr[i]:self._ptr[i + 1]].tolist()))

    def _from_arrays(self, i: int, raw: tuple) -> "XdemLine":
        """Line i, made alone, so that the law makes only the lines it is asked about."""
        where, x_ptr, x, rot_ptr, rot, late_ptr, late = raw
        p, targets = float(self._p[i]), frozenset(self._idx[self._ptr[i]:self._ptr[i + 1]].tolist())
        s = int(where.searchsorted(i))
        if s == len(where) or where[s] != i:
            return XdemLine(p, targets)
        signs = [{v >> 1: -1 if v & 1 else 1 for v in values[ptr[s]:ptr[s + 1]].tolist()}
                 for ptr, values in ((rot_ptr, rot), (late_ptr, late))]
        return XdemLine(p, targets, frozenset(x[x_ptr[s]:x_ptr[s + 1]].tolist()), *signs)

    def __iter__(self):
        return (self[i] for i in range(len(self._p)))


# ------------------------------------------------------------------------------ the model
class _FullView(_LineTable):
    """
    The reader's arrays as the lines of a full model whose list is not made yet.

    Read it as a `_LineTable`. The model stays a full one, so it takes the full kernels.
    """

    __slots__ = ()


@dataclass
class XdemModel:
    """
    An xdem file, or a plain Stim DEM, as data: the readout, gauge and hidden qubits, the axes and the lines.

    Attributes:
        num_detectors (int), num_observables (int), num_gauge (int), num_hidden (int): The sizes.
        tc (int): The lines before t_c (the number of lines for a plain DEM).
        axes (list): `XdemAxis` per axis.
        lines (list): `XdemLine` per error line, in file order.
        extended (bool): Whether the file has the xdem header.
        absorbed (tuple or None): (N, mass) of the `# xdem absorbed` comment.
        detector_coords (dict): The coordinates of a plain DEM's `detector(...)` lines, as text.
    """

    num_detectors: int
    num_observables: int
    num_gauge: int = 0
    num_hidden: int = 0
    tc: int = 0
    axes: list = field(default_factory=list)
    lines: list = field(default_factory=list)
    extended: bool = False
    absorbed: tuple | None = None
    detector_coords: dict = field(default_factory=dict)

    def __getstate__(self):
        self.axes, self.lines   # pickles and copies hold them, in the order of the fields
        state = self.__dict__
        state.pop("_unmade_axes", None)
        state.pop("_unmade_lines", None)
        state.pop("_flat", None)
        if (view := state.pop("_view", None)) is not None:
            kernel = state.get("_memo", {}).get("kernel")
            if kernel is not None and kernel[0] is view:
                del state["_memo"]["kernel"]
        return {**{f.name: state[f.name] for f in fields(self) if f.name in state}, **state}

    @classmethod
    def from_file(cls, path, *, sampler_only: bool = False, threads=None) -> "XdemModel":
        """
        Reads an xdem file, or a plain Stim DEM, from disk (UTF-8): xtim's `XdemSampler.from_file`.

        The default is `read_xdem` on the file's text. A full load constructs independent,
        mutable lines even when the native reader parses plain errors as one block.
        With `sampler_only=True`, an `xdem 1` file
        is read in one pass, in blocks of complete lines, and the error lines are kept as flat arrays (the
        probabilities, and the targets in CSR form), with objects only for the lines that carry an
        `x`, `rot` or `late` field. Nothing is dropped: every method gives the bytes of the full
        load (`law`, `sample` for the same seed, `exact_law`, `to_text`, `to_model`), and `lines`
        is a read-only sequence of detached values. Use a full load to edit lines. A plain Stim DEM
        is read in full (its `repeat` blocks are unrolled), and `sampler_only` is then False, as in xtim.
        The fallback reuses the open file from its initial position, buffering non-seekable input for replay.

        Args:
            path (str, os.PathLike or int): The file. A file descriptor is read from its current
                position and closed by the reader.
            sampler_only (bool): Keep the plain lines as arrays.
            threads (int, optional): xtim's argument, None or a positive integer. The reader runs on
                the calling thread, so no byte of the model depends on it.

        Returns:
            XdemModel: The model of the file.

        Raises:
            ValueError: As `read_xdem` raises, with the same text. For a file of sdim's own model
                text (`MagicDetectorErrorModel.write_to_file`), naming
                `MagicDetectorErrorModel.read_from_file`.
            TypeError: If `sampler_only` is not a bool, or `threads` is not None or an integer.
        """
        if not isinstance(sampler_only, bool):
            raise TypeError(f"sampler_only must be a bool, got {type(sampler_only).__name__}")
        _check_threads(threads)
        if isinstance(path, (str, bytes, os.PathLike)) and (read := _native_read()) is not None:
            return _load_path(read, os.fspath(path), sampler_only)
        if not sampler_only and isinstance(path, (str, bytes, os.PathLike)):
            # A full path read needs no incremental decoder. Keep the text
            # wrapper for passed-in descriptors, which may be nonblocking.
            with open(path, "rb", buffering=0) as source:
                return read_xdem(_decode(source.read()))
        with open(path, encoding="utf-8") as source:
            if not sampler_only:
                return read_xdem(source.read())
            return _read_stream(source if source.seekable() else StringIO(source.read()))

    @property
    def sampler_only(self) -> bool:
        """Whether the plain lines are kept as arrays (`from_file(..., sampler_only=True)` of an xdem file)."""
        lines = self._line_view()
        return isinstance(lines, _LineTable) and type(lines) is not _FullView

    def _as_read(self, name: str):
        """
        (the function `name` of sdim._native, the arrays of the file) while the model is as read and
        nothing that the function repeats is replaced, else None.

        The arrays are (p, ptr, idx, special, axes, detectors, observables).
        """
        state = self.__dict__
        flat = state.get("_flat")
        if flat is None:
            return None
        p, _, _, _, packed, nd, no = flat
        if ("axes" in state and (packed or state["axes"])
                or "lines" in state and not (type(state["lines"]) is _LineTable and state["lines"]._p is p)):
            return None
        found = state["num_detectors"], state["num_observables"]
        if type(found[0]) is not int or type(found[1]) is not int or found != (nd, no):
            return None
        function = getattr(_native(), name, None)
        return None if function is None or not _unhooked() or _replaced() else (function, flat)

    def _line_view(self):
        """
        The lines, to read: `lines`, or a table over the reader's arrays while the list is not made.

        Sampling, the law and the writer go through this, so they make no line object that the
        answer does not need. A caller must not change what it gets.
        """
        state = self.__dict__
        if "lines" not in state and (unmade := state.get("_unmade_lines")) is not None:
            view = state.get("_view")
            if view is None:
                make, p, ptr, idx, special, _ = unmade[0].args
                view = state.setdefault("_view", _FullView(p, ptr, idx, {}) if special is None else
                                        _FullView._deferred(p, ptr, idx,
                                                             partial(_make_lines, make, p, ptr, idx, special, False)))
            return view
        return self.lines

    def _special_lines(self):
        """(index, line) of the lines with an `x`, `rot` or `late` field, in file order."""
        lines = self._line_view()
        if isinstance(lines, _LineTable):
            return sorted(lines._special.items())
        return [(i, line) for i, line in enumerate(lines) if line.x or line.rot or line.late]

    def _readout_sizes(self) -> tuple[int, int]:
        # Counts can be edited after construction. Add and shift them as Python integers.
        return operator.index(self.num_detectors), operator.index(self.num_observables)

    def _kernel_tables(self, targets=None) -> tuple:
        """
        The file as the arrays of `_magic_xdem_kernel.block_laws`: the targets, exponents and x fields
        of the lines as CSR, and img, gauge and sign of the axes as words. Kept with `_bitsets`.
        """
        memo = self._bitsets()
        if targets is None:
            _, _, ptr, idx = self._arrays()
            targets = ptr, idx
        # The compact sequence is read-only. An eager list can change even
        # when its length and every line object's identity stay the same.
        cached = memo.get("kernel")
        lines = self._line_view()
        compact = isinstance(lines, _LineTable)
        if cached is not None and compact and cached[0] is lines:
            return targets + cached[1]
        exponents = getattr(_native(), "xdem_exponents", None) if compact else None
        raw = lines._fields() if exponents is not None else None
        fields = [] if raw is not None else self._special_lines()
        if cached is not None and not compact and isinstance(cached[0], list):
            previous = cached[0]
            if len(previous) == len(fields) and all(
                    i == j and line.x == x and line.rot == rot and line.late == late
                    for (i, line), (j, x, rot, late) in zip(fields, previous)):
                return targets + cached[1]
        n = sum(self._readout_sizes())
        words = max(1, (n + 63) // 64)
        n_axes = self.num_axes
        img = np.zeros((n_axes, words), dtype=np.uint64)
        gw = max(1, (operator.index(self.num_gauge) + 63) // 64)
        gauge = np.zeros((n_axes, gw), dtype=np.uint64)
        sign = np.zeros(n_axes, dtype=np.int64)
        for a, ax in enumerate(self.axes):
            for j in ax.img:
                img[a, j >> 6] |= np.uint64(1) << np.uint64(j & 63)
            for k in ax.gauge:
                gauge[a, k >> 6] |= np.uint64(1) << np.uint64(k & 63)
            sign[a] = ax.sign
        n_lines = len(lines)
        e_ptr = np.zeros(n_lines + 1, dtype=np.int64)
        x_ptr = np.zeros(n_lines + 1, dtype=np.int64)
        e_axis, e_val, x_axis = [], [], []
        for i, line in fields:
            for a in sorted(set(line.rot) | set(line.late)):
                e = line.exponent(a)
                if e:
                    e_axis.append(a)
                    e_val.append(e)
            x_axis.extend(sorted(line.x))
            e_ptr[i + 1] = len(e_axis)
            x_ptr[i + 1] = len(x_axis)
        # the pointers of the plain lines between the special ones: running maxima
        e_ptr = np.maximum.accumulate(e_ptr)
        x_ptr = np.maximum.accumulate(x_ptr)
        if raw is None:
            columns = (e_ptr, np.array(e_axis, dtype=np.int64), np.array(e_val, dtype=np.int64), x_ptr,
                       np.array(x_axis, dtype=np.int64))
        else:
            columns = exponents(n_lines, raw)
        tables = (*columns, img, gauge, sign)
        snapshot = lines if compact else [
            (i, frozenset(line.x), dict(line.rot), dict(line.late)) for i, line in fields]
        memo["kernel"] = snapshot, tables
        return targets + tables

    def _arrays(self, *, omit_empty_mask=False, packed_shots=None) -> tuple:
        """Probabilities, special-line mask and CSR targets, or (None, masks) for narrow plain packed rows."""
        lines = self._line_view()
        n = len(lines)
        compact = type(lines) is _LineTable
        use_table = isinstance(lines, _LineTable)
        raw = lines._fields() if use_table else None
        view = lines if use_table else None   # held: another thread may make the list meanwhile
        del lines
        fields = [] if raw is not None else self._special_lines()
        special = None
        if fields or raw is not None or not omit_empty_mask:
            special = np.zeros(n, dtype=bool)
            if raw is not None:
                special[raw[0]] = True
            for i, _ in fields:
                special[i] = True
        if use_table:
            columns = view._p, special, view._ptr, view._idx
            if compact and omit_empty_mask and special is not None and 64 < n <= 1023:
                return _CompactColumns(columns)
            return columns
        p = np.fromiter((line.p for line in self.lines), dtype=np.float64, count=n)
        if (special is None and packed_shots is not None and n * packed_shots < 2 ** 62
                and (width := sum(self._readout_sizes())) <= 64 and type(self.lines) is list
                and _ordinary_lines(self.lines)):
            from ._backend import _native
            convert = getattr(_native(), "plain_xdem_masks", None)
            if convert is not None:
                masks = convert([line.targets for line in self.lines], width)
                if masks is not None:
                    return p, special, None, masks
        ptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum([len(line.targets) for line in self.lines], out=ptr[1:])
        idx = np.fromiter((t for line in self.lines for t in sorted(line.targets)), dtype=np.int64, count=int(ptr[-1]))
        return p, special, ptr, idx

    def _length(self, name: str) -> int:
        """len of `axes` or `lines`, which are not made for it."""
        state = self.__dict__
        unmade = None if name in state else state.get("_unmade_" + name)
        return len(getattr(self, name)) if unmade is None else unmade[1]

    @property
    def num_axes(self) -> int:
        return self._length("axes")

    @property
    def num_lines(self) -> int:
        return self._length("lines")

    @property
    def num_rotating(self) -> int:
        """The lines with a rotation."""
        if "_flat" in self.__dict__ and (found := self._as_read("xdem_rotating")) is not None:
            count, flat = found
            return 0 if flat[3] is None else count(flat[3])
        lines = self._line_view()
        raw = lines._fields() if type(lines) in (_LineTable, _FullView) else None
        if raw is not None:
            return int(np.count_nonzero((np.diff(raw[3]) > 0) | (np.diff(raw[5]) > 0)))
        return sum(1 for _, line in self._special_lines() if line.rot or line.late)

    @property
    def late_axes(self) -> list:
        """The axes with a non-zero late exponent on some line."""
        lines = self._line_view()
        raw = lines._fields() if type(lines) in (_LineTable, _FullView) else None
        if raw is not None:
            return np.flatnonzero(np.bincount(raw[6] >> 1)).tolist()
        return sorted({a for _, line in self._special_lines() for a in line.late})

    # -------------------------------------------------------------- the law
    def _bitsets(self) -> dict:
        """
        The image and gauge bitsets and derived laws depend on the current axis definitions.
        """
        key = (self.num_detectors, self.num_observables, self.num_gauge, len(self._line_view()),
               tuple((ax.sign, frozenset(ax.img), frozenset(ax.gauge)) for ax in self.axes))
        memo = self.__dict__.get("_memo")
        if memo is None or memo["key"] != key:
            memo = {"key": key, "img": [_bits(ax.img) for ax in self.axes],
                    "gauge": [_bits(ax.gauge) for ax in self.axes], "odd": {}}
            self.__dict__["_memo"] = memo
        return memo

    def _composite(self, ids, alone: bool = False) -> tuple:
        """(F, tau, eta) of the fired lines: repeats cancel, composed in file order (23.3)."""
        lines = self._line_view()
        n = len(lines)
        count: dict = {}
        for i in ids:
            i = int(i)
            if not 0 <= i < n:
                raise IndexError(f"line {i} is out of range: the file has {n} lines")
            count[i] = count.get(i, 0) ^ 1
        F = 0
        tau: set = set()
        eta: dict = {}
        raw = lines._fields() if alone and type(lines) in (_LineTable, _FullView) else None
        for i in sorted(k for k, c in count.items() if c):
            line = lines[i] if raw is None else lines._from_arrays(i, raw)
            F ^= _bits(line.targets)
            if not (line.x or line.rot or line.late):
                continue
            for a in set(line.rot) | set(line.late):
                e = line.exponent(a)
                if e:
                    e = (-e) % 4 if a in tau else e
                    eta[a] = (eta.get(a, 0) + e) % 4
            tau ^= set(line.x)
        return F, tau, {a: e for a, e in eta.items() if e}

    def _law_bits(self, ids) -> tuple:
        """(offset, coins) as int bitsets over the readout: Theorem 19.1 on the axes of the file."""
        memo = self.__dict__.get("_memo")
        # One question makes only its own lines. A second one makes them all, once.
        F, _, eta = self._composite(ids, alone=memo is None or "asked" not in memo)
        memo = self._bitsets()
        memo["asked"] = True
        img_of, gauge_of = memo["img"], memo["gauge"]
        axes = self.axes
        offset = F
        odd = []
        for a, e in sorted(eta.items()):
            img = img_of[a]
            if not img:
                continue
            if e == 2:
                offset ^= img
            else:
                odd.append(a)
        if not odd:
            return offset, []
        # the coins and y depend on the odd axes only, so they are kept per set of odd axes
        key = tuple(odd)
        found = memo["odd"].get(key)
        if found is None:
            # coins: one row per gauge column k, sum of img_a over the odd axes with kappa_ak = 1
            rows: dict = {}
            for a in odd:
                img = img_of[a]
                for k in axes[a].gauge:
                    rows[k] = rows.get(k, 0) ^ img
            coins = _rref_bits(rows.values())
            found = memo["odd"][key] = (coins, {c & -c: c for c in coins},
                                        _half_weight_solution([gauge_of[a] for a in odd]))
        coins, basis, y = found
        # offset: sum over Od of (h_a + b_a + y_a) img_a, eta = 1 + 2 h with our eta = -xtim's eta
        for idx, a in enumerate(odd):
            h = ((-eta[a]) % 4) >> 1
            if (h + axes[a].sign + ((y >> idx) & 1)) & 1:
                offset ^= img_of[a]
        return _reduce_into(basis, offset), coins

    def law(self, lines, *, postselect=None) -> XdemLaw:
        """
        The exact law of the detectors and observables when exactly `lines` fire.

        A hypothesis is a set of lines, as in xtim: the order does not matter, and a line listed twice
        is a line that did not fire. This is a convention of the hypothesis, not the operator of the
        line applied twice: for `error(0.1) rot +Q0` the square of the operator rotates by pi/2, and
        `law([0, 0])` is the law of no fault. The law is uniform on `offset + span(coins)`, relative
        to the noiseless values. With `postselect` (a bool mask over the detectors, or distinct
        detector indices), the acceptance and the observables given acceptance, as xtim's
        `XdemSampler.law` returns them.
        """
        if ("_flat" in self.__dict__ and postselect is None and type(lines) is list
                and (found := self._as_read("xdem_law")) is not None):
            law, flat = found
            if (answer := law(lines, *flat)) is not None:
                off, coins, marginals, all_zero = answer
                return XdemLaw(off, coins, 1.0, marginals, all_zero)
        nd, no = self._readout_sizes()
        n = nd + no
        offset, coins = self._law_bits(lines)
        off = np.array([(offset >> j) & 1 for j in range(n)], dtype=np.uint8)
        cmat = np.array([[(c >> j) & 1 for j in range(n)] for c in coins], dtype=np.uint8).reshape(len(coins), n)
        mask = _mask_of(postselect, nd)
        mbits = _bits(np.flatnonzero(mask).tolist()) if mask is not None else 0
        # the accepted affine space: offset + K restricted to x_M = 0
        sub: dict = {}
        for c in coins:
            _insert(sub, c & mbits)
        if _reduce_into(sub, offset & mbits):
            nan = np.full(no, np.nan)
            return XdemLaw(off, cmat, 0.0, nan, float("nan"))
        acceptance = 2.0 ** -len(sub)
        # a point x0 of the accepted space and the kernel K = {k in coins: k_M = 0}
        x0 = offset
        tracked = {}
        for c in coins:
            v, comb = c & mbits, c
            while v:
                low = v & -v
                if low not in tracked:
                    break
                pv, pc = tracked[low]
                v ^= pv
                comb ^= pc
            if v:
                tracked[v & -v] = (v, comb)
                for p in list(tracked):
                    if p != v & -v and tracked[p][0] & (v & -v):
                        tracked[p] = (tracked[p][0] ^ v, tracked[p][1] ^ comb)
        r = x0 & mbits
        while r:
            low = r & -r
            pv, pc = tracked[low]
            r ^= pv
            x0 ^= pc
        kernel: dict = {}
        for c in coins:
            v, comb = c & mbits, c
            while v:
                low = v & -v
                pv, pc = tracked[low]
                v ^= pv
                comb ^= pc
            _insert(kernel, comb)
        obs_mask = ((1 << no) - 1) << nd
        free = 0
        for v in kernel.values():
            free |= v & obs_mask
        marg = np.array([0.5 if (free >> (nd + k)) & 1 else float((x0 >> (nd + k)) & 1)
                         for k in range(no)])
        kl: dict = {}
        for v in kernel.values():
            _insert(kl, v & obs_mask)
        all_zero = 0.0 if _reduce_into(kl, x0 & obs_mask) else 2.0 ** -len(kl)
        return XdemLaw(off, cmat, acceptance, marg, all_zero)

    # -------------------------------------------------------------- sdim's model
    def virtual_gates(self) -> tuple:
        """
        One gate per rotation of the file: (axis of each gate, weight of each gate, gates after each line).

        xtim writes one axis per Pauli, and gates about the same Pauli share it. A line then rotates
        an axis by the net weight of its gates after the line. sdim's model has one axis per gate.
        For each axis a and each side of t_c, let l_1 < ... < l_k be the lines that shift a (their
        field `x` holds a), with exponents E_1, ..., E_k on that side. We put a gate of weight
        E_i - E_(i+1) (E_(k+1) = 0) right after l_i, as one gate of weight +1 or -1, or two of
        weight +1 for 2, and none for 0. Then every line has, on that side, the exponent of the
        sum of the weights of the gates after it, and every set of fired lines has the composite
        of the file (section 23.3 of `MAGIC.md`). The gates of axis a keep its row img, gauge row
        and sign.

        Returns:
            tuple: (gate_axis, gate_weight, after): the file axis and the weight of each gate, and
                for each line the gates that come after it on the axes it shifts.

        Raises:
            ValueError: If a line rotates an axis that its field `x` does not shift. This happens
                for the faults between two CCZ gates, whose residue is a CZ: sdim's model writes a
                rotation only for an axis that the fault shifts, so the file has no form there,
                and `law` and `sample` of this model are the only route for it.
        """
        return self._virtual_gates()[:3]

    def virtual_gate_late(self) -> list:
        """
        Whether each gate of `virtual_gates` comes from the side after t_c (the field `late`), in its order.

        A gate from `late` rotates its axis after t_c: these are the late axes of the file, the axes
        that read-to-branch (r2b) acts on. The gates from `rot` give False.

        Raises:
            ValueError: As `virtual_gates` raises.
        """
        return self._virtual_gates()[3]

    def _virtual_gates(self) -> tuple:
        """(gate_axis, gate_weight, after, gate_late) of `virtual_gates` and `virtual_gate_late`."""
        shifting: dict = {}
        for j, line in enumerate(self.lines):
            for a in set(line.rot) | set(line.late):
                if line.exponent(a) and a not in line.x and (line.rot.get(a) or line.late.get(a)):
                    raise XdemError(f"error line {j} rotates axis Q{a} without shifting it (a CZ residue, as between "
                                    "two CCZ gates): sdim's model has no form for it. Use the law and sample of "
                                    "XdemModel")
            for a in line.x:
                shifting.setdefault(a, []).append(j)
        gate_axis, gate_weight, gate_late = [], [], []
        after: list = [[] for _ in self.lines]
        for a in range(self.num_axes):
            lines = shifting.get(a, [])
            for side in ("rot", "late"):
                exps = [getattr(self.lines[j], side).get(a, 0) % 4 for j in lines] + [0]
                for i, j in enumerate(lines):
                    w = (exps[i] - exps[i + 1]) % 4
                    weights = {0: [], 1: [1], 2: [1, 1], 3: [-1]}[w]
                    for weight in weights:
                        g = len(gate_axis)
                        gate_axis.append(a)
                        gate_weight.append(weight)
                        gate_late.append(side == "late")
                        for jj in lines[:i + 1]:
                            after[jj].append(g)
        return gate_axis, gate_weight, after, gate_late

    def to_model(self):
        """
        The file as sdim's model at q = 2, a `MagicDetectorErrorModel` (section 23.3 of `MAGIC.md`).

        Each gate of `virtual_gates` is an axis with the row img, the gauge row kappa over the gauge
        qubits of the file and the sign (as the phase b) of its file axis, and its weight. Each error
        line becomes a rank-1 mechanism with probability 2 p (a line of sdim flips its row with half
        its probability), whose row is the line's targets and whose shift tau is the set of gates
        after it. The hidden qubits are not needed by the law and are left out. Every set of lines
        has the law of the file, which the tests check against `law`.

        Raises:
            ValueError: As `virtual_gates` raises, and for a line probability above 1/2.
        """
        from .magic import MagicDetectorErrorModel

        gate_axis, gate_weight, after = self.virtual_gates()
        nd = self.num_detectors

        def csr(rows):
            ptr = np.zeros(len(rows) + 1, dtype=np.int64)
            idx = []
            for i, row in enumerate(rows):
                idx.extend(sorted(row))
                ptr[i + 1] = len(idx)
            return ptr, np.array(idx, dtype=np.int64), np.ones(len(idx), dtype=np.int64)

        img = csr([self.axes[a].img for a in gate_axis])
        kap = csr([self.axes[a].gauge for a in gate_axis])
        prob = []
        for i, line in enumerate(self.lines):
            if line.p > 0.5:
                raise XdemError(f"error line {i} has p = {line.p} above 1/2, which no line of sdim holds")
            prob.append(2.0 * line.p)
        f = csr([line.targets for line in self.lines])
        tau = csr(after)
        nl = len(self.lines)
        return MagicDetectorErrorModel(
            2, nd, self.num_observables, self.num_gauge, np.array(gate_weight, dtype=np.int64),
            np.array([self.axes[a].sign for a in gate_axis], dtype=np.int64), *img, *kap,
            np.array(prob, dtype=np.float64), np.arange(nl + 1, dtype=np.int64), np.full(nl, -1, dtype=np.int64), [],
            *f, *tau, sources=[f"line {i}" for i in range(nl)])

    def to_dem(self):
        """
        The lines as a `DetectorErrorModel` of `sdim.dem` at q = 2, for a file whose lines rotate nothing.

        Each line is a rank-1 mechanism with probability 2 p. A plain Stim DEM read by `read_xdem`
        is such a file.

        Raises:
            ValueError: If a line has an `x`, `rot` or `late` field, or p above 1/2.
        """
        from .dem import DetectorErrorModel, ErrorMechanism

        mechanisms = []
        for i, line in enumerate(self.lines):
            if line.x or line.rot or line.late:
                raise XdemError(f"error line {i} has an x, rot or late field: use to_model for an extended file")
            if line.p > 0.5:
                raise XdemError(f"error line {i} has p = {line.p} above 1/2, which no line of sdim holds")
            if line.targets:
                mechanisms.append(ErrorMechanism(2.0 * line.p, [{t: 1 for t in sorted(line.targets)}], f"line {i}"))
        return DetectorErrorModel(2, self.num_detectors, self.num_observables, mechanisms)

    # -------------------------------------------------------------- sampling
    @staticmethod
    def _draw_distinct(cuts, lines, tables, masks, draw_pool, stop):
        """Share solves by odd axes, but keep the shifts and each block's own coin stream."""
        from ._magic_xdem_kernel import block_laws, distinct_masks, draw_masks, subset_counts

        indexed = distinct_masks(cuts, lines, masks, tables[7])
        if indexed is None:
            return None
        ids, shifts, keys = indexed
        offsets, ptr, coins = block_laws(cuts, lines, *tables, odd_sets=keys)
        pool = draw_pool(0, stop, subset_counts(ids, ptr))
        draw_masks(ids, shifts, offsets, ptr, coins, pool)
        return shifts

    def sample(self, shots: int, *, seed=None, postselect=None, threads=None, bit_packed: bool = False):
        """
        Exact samples of the detectors and observables of the file, relative to their noiseless values.

        Each line fires with its probability, independently (section 23.5 of `MAGIC.md`). A shot
        whose fired lines are all plain (no `x`, `rot` or `late`) is the XOR of their targets,
        computed directly from the targets by a native or numba kernel. Any other shot draws from the
        law of all its fired lines in file order (`law`): its offset plus a uniform element of
        its coin space. Large two-word readouts can share the solve for
        equal odd-axis sets within a call, never the drawn coins.

        Seeding and threads: the fired lines of all shots are drawn from the first child of the
        seed's `SeedSequence`, and the coins of shots 256 b to 256 b + 255 from a generator that
        depends on the seed and b alone. Sparse blocks share a kernel call, but never a coin
        stream. The numba kernel `_magic_xdem_kernel.block_laws` runs on `threads` threads,
        releases the interpreter lock and gives the law of `law` word for word. The rows do
        not depend on the number of threads.

        Args:
            shots (int): Number of shots. With `postselect`, the attempted shots.
            seed: An int, None or a `numpy.random.SeedSequence`.
            postselect: A bool mask over the detectors, or distinct detector indices. The shots in
                which a masked detector is 1 are discarded.
            threads (int, optional): The threads that draw the blocks: None or 1 for the calling
                thread only.
            bit_packed (bool): Pack detectors and observables separately, with column j in bit
                j % 8 of byte j // 8 and unused bits zero. Defaults to False.

        Returns:
            tuple: (dets, obs), uint8 arrays of shape (shots, D) and (shots, O), or widths
                ceil(D / 8) and ceil(O / 8) when packed. With `postselect`, the kept shots
                and a third item, a dict with `attempts`, `passed` and `discarded`.
        """
        if (type(shots) is int and shots == 1 and type(seed) is int and 0 <= seed < 2 ** 64 and postselect is None
                and threads is None and "_flat" in self.__dict__ and (found := self._as_read("xdem_one")) is not None):
            draw, flat = found
            nd, no = flat[5], flat[6]
            if bit_packed:
                dets = np.zeros((1, (nd + 7) // 8), dtype=np.uint8)
                obs = np.zeros((1, (no + 7) // 8), dtype=np.uint8)
                draw(seed, *flat, dets, obs)
                return dets, obs
            out = np.zeros((1, nd + no), dtype=np.uint8)
            draw(seed, *flat, out, None)
            return out[:, :nd], out[:, nd:]
        shots = operator.index(shots)
        if shots < 0:
            raise ValueError(f"shots must be non-negative, not {shots}")
        threads = _check_threads(threads)
        nd, no = self._readout_sizes()
        mask = _mask_of(postselect, nd)
        root = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
        rng = np.random.default_rng(np.random.SeedSequence(root.entropy, spawn_key=(*root.spawn_key, 0)))
        n = nd + no
        if bit_packed:
            dets = np.zeros((shots, (nd + 7) // 8), dtype=np.uint8)
            obs = np.zeros((shots, (no + 7) // 8), dtype=np.uint8)
        else:
            out = np.zeros((shots, n), dtype=np.uint8)
            dets, obs = out[:, :nd], out[:, nd:]
        columns = self._arrays(omit_empty_mask=True, packed_shots=shots if bit_packed else None)
        compact = type(columns) is _CompactColumns
        p, extended, ptr, idx = columns
        del columns
        rows = ()
        subsets = None
        if extended is None and len(p) * shots < 2 ** 62:
            fs, first = _fired(rng, shots, p, ranges=True)
            if len(fs):
                if ptr is None:
                    from ._backend import _native
                    apply = getattr(_native(), "xor_xdem_masks", None)
                    if apply is None:
                        from ._magic_xdem_kernel import xor_plain_masks as apply
                    apply(dets, obs, nd, fs, first, idx)
                elif bit_packed:
                    from ._backend import _native
                    apply = getattr(_native(), "xor_xdem_ranges", None) if self.sampler_only else None
                    if apply is None:
                        from ._magic_xdem_kernel import xor_plain_ranges as apply
                    apply(dets, obs, nd, fs, first, ptr, idx)
                else:
                    from ._magic_xdem_kernel import xor_plain_ranges
                    xor_plain_ranges(out, None, nd, fs, first, ptr, idx)
        else:
            # Large batches of short models can share the laws of repeated line sets, never the draws.
            if (len(p) <= 1023 and n <= 64 and (gauge_count := _group_gauge(self.num_gauge)) is not None
                    and shots >= 4096
                    and extended is not None and extended.any() and shots * (rate := p.sum()) >= 4096
                    and (len(p) <= 64 or rate <= 1)):
                fs, first = _fired(rng, shots, p, ranges=True)
                if len(fs) >= 4096 and _index_by_shot(shots, len(fs)):
                    from ._magic_xdem_kernel import group_subsets
                    dtype = np.uint8 if len(p) <= 8 else np.uint64
                    grouped = group_subsets(fs, first, np.zeros(shots, dtype=dtype))
                    if grouped is not None:
                        rows, subsets, cuts, sl = grouped
                if subsets is None:
                    fl = np.repeat(np.arange(len(p), dtype=np.int64), np.diff(first))
            else:
                fs, fl = _fired(rng, shots, p)
            if len(fs) and subsets is None:
                from ._magic_xdem_kernel import xor_plain

                special = None
                if extended is not None:
                    special = np.zeros(shots, dtype=bool)
                    special[fs[extended[fl]]] = True
                    rows = np.flatnonzero(special)
                if bit_packed:
                    xor_plain(dets, fs, fl, special, ptr, idx, nd, obs)
                else:
                    xor_plain(out, fs, fl, special, ptr, idx)
        if len(rows):
            from ._magic_xdem_kernel import apply_coins, block_laws

            tables = self._kernel_tables((ptr, idx))
            # _fired is in file order. Stable grouping preserves it even for plain lines
            # sharing a shot with a rotation. Slice the resulting CSR at block boundaries.
            if subsets is not None:
                from ._magic_xdem_kernel import draw_subsets, subset_counts
                # Only the sparse (six IDs per set) index can amortize both
                # a scan of the compact file and a private odd-axis table here.
                if (compact and len(cuts) - 1 >= 512
                        and type(p) is np.ndarray and 64 < len(p) <= len(sl)
                        and _subset_masks_fit(nd, no, gauge_count, tables)):
                    from ._magic_xdem_kernel import line_masks, new_odd_cache
                    laws = block_laws(cuts, sl, *tables, new_odd_cache(), line_masks(tables))
                else:
                    laws = block_laws(cuts, sl, *tables)
            elif _index_by_shot(shots, len(fs)):
                from ._magic_xdem_kernel import group_lines
                cuts, sl = group_lines(fs, fl, special, rows)
            else:
                selected = special[fs]
                ss, sl = fs[selected], fl[selected]
                order = np.argsort(ss, kind="stable")
                ss, sl = ss[order], sl[order]
                cuts = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1], True])
            reuse = masks = None
            if (subsets is None and 8 < len(self.axes) <= 128 and 0 < self.num_gauge <= 64
                    and n <= 128 and len(rows) >= 4096 * (threads or 1)):
                from threading import local
                reuse = local()
                if len(self._line_view()) <= min(len(rows), 16384):
                    from ._magic_xdem_kernel import line_masks
                    masks = line_masks(tables)
            blocks = rows >> 8
            edges = np.flatnonzero(np.r_[True, blocks[1:] != blocks[:-1], True]).tolist()
            # A single worker can handle more one-word rows together. At
            # most 16 coins per row keeps the coin array within 256 KiB.
            limit = 2048 if n <= 64 and self.num_gauge <= 16 and (threads or 1) == 1 else 256
            from ._backend import _native

            # The native mixer extends the four-word pool of (1,) by one 32-bit block ID.
            coin_bits = getattr(_native(), "xdem_coin_bits", None)
            if (coin_bits is not None and type(rng.bit_generator) is np.random.PCG64
                    and type(root.entropy) is int and root.entropy.bit_length() <= 128 and not root.spawn_key
                    and blocks.dtype == np.int64 and blocks[-1] < 2 ** 32):
                prefix = np.random.SeedSequence(root.entropy, spawn_key=(1,)).pool
            else:
                coin_bits = None

            # Group sparse blocks for the law kernel, never for the random streams.
            groups = [0]
            for k in range(1, len(edges) - 1):
                if edges[k + 1] - edges[groups[-1]] > limit:
                    groups.append(k)
            groups.append(len(edges) - 1)

            def draw(k: int) -> np.ndarray | None:
                first, stop = groups[k], groups[k + 1]
                a, b = edges[first], edges[stop]
                if subsets is not None:
                    coin_ptr = subset_counts(subsets[a:b], laws[1])
                else:
                    shot_ptr = cuts[a:b + 1] - cuts[a]
                    shot_lines = sl[cuts[a]:cuts[b]]
                    cache = None
                    if reuse is not None:
                        if not hasattr(reuse, "cache"):
                            from ._magic_xdem_kernel import new_odd_cache
                            reuse.cache = new_odd_cache()
                        cache = reuse.cache
                    offsets, coin_ptr, coins = block_laws(shot_ptr, shot_lines, *tables, cache, masks)
                if subsets is None and not len(coins):
                    return offsets
                pool = draw_pool(first, stop, coin_ptr)
                if subsets is not None:
                    draw_subsets(subsets[a:b], *laws, pool, rows[a:b], nd, dets, obs, bit_packed)
                    return None
                return apply_coins(offsets, coin_ptr, coins, pool)

            def draw_pool(first, stop, coin_ptr):
                a = edges[first]
                if coin_bits is not None:
                    return coin_bits(prefix, blocks[a:edges[stop]], coin_ptr)
                pools = []
                for i in range(first, stop):
                    count = int(coin_ptr[edges[i + 1] - a] - coin_ptr[edges[i] - a])
                    if count:
                        block = int(blocks[edges[i]])
                        coin_rng = np.random.default_rng(
                            np.random.SeedSequence(root.entropy, spawn_key=(*root.spawn_key, 1, block)))
                        pools.append(coin_rng.integers(0, 2, size=count, dtype=np.uint8))
                if pools:
                    return pools[0] if len(pools) == 1 else np.concatenate(pools)
                return np.empty(0, dtype=np.uint8)

            shared = None
            if (masks is not None and n > 64 and self.num_gauge <= 32
                    and 16384 <= len(rows) <= 131072 and (threads or 1) == 1):
                shared = self._draw_distinct(cuts, sl, tables, masks, draw_pool, len(edges) - 1)
            keys = range(len(groups) - 1)
            if shared is None:
                if threads is None or threads == 1 or len(keys) < 2:
                    done = [draw(k) for k in keys]
                else:
                    from concurrent.futures import ThreadPoolExecutor

                    with ThreadPoolExecutor(max_workers=threads) as pool_ex:
                        done = list(pool_ex.map(draw, keys))
            if n and subsets is None:
                words = shared if shared is not None else np.concatenate(done)
                data = words.astype("<u8", copy=False).view(np.uint8).reshape(len(rows), -1)
                if bit_packed:
                    from ._magic_xdem_kernel import split_packed
                    split_packed(data, rows, nd, dets, obs)
                else:
                    out[rows] = np.unpackbits(data, axis=1, count=n, bitorder="little")
        if mask is None:
            return dets, obs
        if bit_packed:
            bits = np.packbits(mask, bitorder="little")
            columns = np.flatnonzero(bits)
            keep = ~(dets[:, columns] & bits[columns]).any(axis=1)
        else:
            keep = ~(dets[:, mask] != 0).any(axis=1)
        counts = {"attempts": shots, "passed": int(keep.sum()), "discarded": int(shots - keep.sum())}
        return dets[keep], obs[keep], counts

    def exact_law(self, max_lines: int = 16) -> dict:
        """
        The joint law of the file over all its lines, {outcome bits: probability}, by enumerating the subsets of lines.

        For tests on small files. Raises ValueError above `max_lines` lines.
        """
        if self.num_lines > max_lines:
            raise ValueError(f"exact_law enumerates 2**{self.num_lines} subsets of lines, above 2**{max_lines}")
        out: dict = {}
        for mask in range(1 << self.num_lines):
            ids = [i for i in range(self.num_lines) if (mask >> i) & 1]
            w = 1.0
            for i, line in enumerate(self.lines):
                w *= line.p if (mask >> i) & 1 else 1.0 - line.p
            if w == 0.0:
                continue
            offset, coins = self._law_bits(ids)
            share = w / (1 << len(coins))
            for sub in range(1 << len(coins)):
                x = offset
                for j, c in enumerate(coins):
                    if (sub >> j) & 1:
                        x ^= c
                out[x] = out.get(x, 0.0) + share
        return out

    # -------------------------------------------------------------- text
    def to_text(self) -> str:
        """
        The file in xtim's canonical spelling, which `read_xdem` reads back to an equal model.

        A file that xtim wrote comes back byte for byte, apart from its comments (`# provenance`
        among them), which the reader skips. Any other file comes back in xtim's spelling: each
        probability with 17 significant digits (`%.17g`, so `error(0.3)` becomes
        `error(0.29999999999999999)`), a plain DEM with its repeat blocks unrolled, its tags, `^`
        separators and cancelling targets dropped, and its detector coordinates as Stim prints them.
        """
        nd = operator.index(self.num_detectors)
        out = []
        if self.extended:
            out.append(f"xdem 1 detectors {nd} observables {self.num_observables} gauge {self.num_gauge} "
                       f"hidden {self.num_hidden} tc {self.tc}")
            if self.absorbed is not None:
                out.append(f"# xdem absorbed faults={self.absorbed[0]} mass={_g17(self.absorbed[1])}")
        head = "".join(line + "\n" for line in out)
        out = []
        touched = np.zeros(0 if self.extended else max(0, nd + operator.index(self.num_observables)), dtype=np.uint8)
        body = self._native_body(nd, None if self.extended else touched)
        if body is None:
            body, touched = self._body(nd)
        else:
            touched = set(np.flatnonzero(touched).tolist())
        if not self.extended:
            for j in range(nd):
                if j in self.detector_coords:
                    out.append(f"detector({self.detector_coords[j]}) D{j}")
                elif j not in touched:
                    out.append(f"detector D{j}")
            out += [f"logical_observable L{k}" for k in range(self.num_observables) if nd + k not in touched]
        text = head + body + "".join(line + "\n" for line in out)
        return text or "\n"

    def _native_body(self, nd: int, touched):
        """The axis and error lines of `to_text` from sdim._native, or None for `_body` to write."""
        write = getattr(_native(), "xdem_write", None)
        if write is None or not _unhooked():
            return None
        axes = self.axes if self.extended else []
        lines = self._line_view()
        if type(lines) in (_LineTable, _FullView):
            raw = lines._fields()
            lines = lines._p, lines._ptr, lines._idx, lines._special if raw is None else raw
        elif type(lines) is not list:
            return None
        # A value of another kind, or a number outside 64 bits, is left to `_body`.
        return write(nd, axes, lines, _PLAIN[0], touched) if -2 ** 63 <= nd < 2 ** 63 else None

    def _body(self, nd: int) -> tuple:
        """The axis and error lines of `to_text` in Python, and the columns the error lines target."""
        name = lambda t: f"D{t}" if t < nd else f"L{operator.index(t) - nd}"  # noqa: E731
        out = []
        if self.extended:
            for a, ax in enumerate(self.axes):
                parts = [f"axis Q{a}"]
                if ax.sign:
                    parts.append("sign -")
                if ax.img:
                    parts.append("img " + " ".join(name(t) for t in sorted(ax.img)))
                if ax.gauge:
                    parts.append("gauge " + " ".join(f"g{t}" for t in sorted(ax.gauge)))
                if ax.hidden:
                    parts.append("hidden " + " ".join(f"h{t}" for t in sorted(ax.hidden)))
                out.append(" ".join(parts))
        touched: set = set()
        for line in self.lines:
            parts = [f"error({_g17(line.p)})"] + [name(t) for t in sorted(line.targets)]
            touched |= line.targets
            if line.x:
                parts.append("x " + " ".join(f"Q{a}" for a in sorted(line.x)))
            if line.rot:
                parts.append("rot " + " ".join(f"{'+' if s > 0 else '-'}Q{a}" for a, s in sorted(line.rot.items())))
            if line.late:
                parts.append("late " + " ".join(f"{'+' if s > 0 else '-'}Q{a}" for a, s in sorted(line.late.items())))
            out.append(" ".join(parts))
        return "".join(line + "\n" for line in out), touched


class _Unmade:
    """
    `XdemModel.axes` or `lines` of a file the native reader read: the list, made when first looked at.

    The model holds `_unmade_<name>`, (a function that makes the list, its length), in its place.
    An instance attribute hides this descriptor, so every other model reads its list as usual.
    """

    def __init__(self, name: str):
        self.name, self.key = name, "_unmade_" + name

    def __get__(self, model, owner=None):
        if model is not None:
            state = model.__dict__
            unmade = state.get(self.key)
            if unmade is not None:
                # Threads that race here all get the list that was stored first.
                made = state.setdefault(self.name, unmade[0]())
                state.pop(self.key, None)
                return made
            if self.name in state:
                return state[self.name]
        raise AttributeError(f"'{owner.__name__}' object has no attribute '{self.name}'")


# Set after the dataclass is made, which would take them for the fields' defaults.
XdemModel.axes = _Unmade("axes")
XdemModel.lines = _Unmade("lines")


def _check_threads(threads):
    """A `threads` argument: None or a positive integer."""
    if threads is None:
        return None

    try:
        threads = operator.index(threads)
    except TypeError:
        raise TypeError(f"threads must be None or a positive integer, not {type(threads).__name__}") from None
    if threads < 1:
        raise ValueError(f"threads must be at least 1, not {threads}")
    return threads


def _group_gauge(value):
    """Keep only an exact integer for masks; preserve the ordinary comparison for custom counts."""
    count = value if type(value) is int else 0
    allowed = value <= 16
    del value
    return count if allowed else None


def _subset_masks_fit(nd, no, gauge, tables) -> bool:
    """Check the actual solver inputs, not a second observation of mutable axes."""
    n = nd + no
    if type(tables) is not tuple or not all(type(column) is np.ndarray for column in tables):
        return False
    _, targets, _, rotations, _, _, flips, img, gauges, signs = tables
    axes = len(img)
    if not (nd >= 0 and no >= 0 and 0 < n <= 64 and 0 < gauge <= 16
            and 8 < axes <= 128 and img.shape == gauges.shape == (axes, 1)):
        return False
    for indices, limit in ((targets, n), (rotations, axes), (flips, axes), (signs, 2)):
        if len(indices) and (indices.min() < 0 or indices.max() >= limit):
            return False
    return int(img.max()) < 1 << n and int(gauges.max()) < 1 << gauge


def _index_by_shot(shots: int, hits: int) -> bool:
    """Prefer a linear scatter over sorting if its one-word-per-shot scratch stays small."""
    return shots <= 4 * hits or (shots <= 1 << 17 and shots <= 32 * hits)


def _fired(rng, shots: int, p: np.ndarray, *, ranges=False) -> tuple:
    """
    (shots, lines) of every firing, each line firing in each shot independently with its probability.

    Line i fires in k_i ~ Binomial(shots, p_i) shots, a uniform k_i-subset. The subsets of all lines
    are drawn at once, with repeats allowed, and a line whose draw repeats a shot is drawn again with
    `Generator.choice` without replacement. A draw without repeats is a uniform subset, so every
    line's subset is uniform. Returned sorted by line, then in draw order. With `ranges`,
    return the start of each line and the end of the last instead of one line ID per hit.
    """
    if not len(p) or not shots:
        return np.zeros(0, dtype=np.int64), np.zeros(len(p) + 1 if ranges else 0, dtype=np.int64)
    counts = rng.binomial(shots, p)
    if ranges:
        # Compress only after the single binomial draw. Custom generators may
        # retain and edit their counts during the subsequent draws.
        lines = len(p)
        exact = type(rng) is np.random.Generator and type(shots) is int
        expand = None
        if exact and lines >= 65536 and counts.shape == (lines,) and counts.dtype == np.int64:
            from ._backend import _native
            native = _native()
            pack = getattr(native, "xdem_pack_counts", None)
            expand = getattr(native, "xdem_offsets", None)
            if pack is not None and expand is not None:
                packed = np.empty(lines, dtype=np.uint8)
                if pack(counts, packed):
                    counts = packed
                del packed
            elif counts.max() <= 255:
                counts = counts.astype(np.uint8)
        first = np.empty(lines + 1, dtype=np.int64)
        if exact and counts.dtype == np.uint8:
            if expand is not None:
                expand(counts, first)
            else:
                # cumsum on bytes alone would allocate a full widened copy.
                first[0] = 0
                first[1:] = counts
                np.cumsum(first, out=first)
        else:
            first[0] = 0
            np.cumsum(counts, out=first[1:])
        n = int(first[-1])
        if exact and n > 1 and _index_by_shot(shots, n):
            counts = None
    else:
        fl = np.repeat(np.arange(len(p), dtype=np.int64), counts)
        n = len(fl)
    fs = rng.integers(0, shots, size=n, dtype=np.int64)
    if n > 1:
        indexed = counts is None or _index_by_shot(shots, n)
        if ranges and indexed:
            from ._backend import _native
            repeated_ranges = getattr(_native(), "xdem_repeats", None)
            if (exact and 65536 <= lines <= (1 << 32) - 1 and lines <= n <= 6 * lines
                    and type(p) is np.ndarray and p.dtype == np.float64
                    and type(fs) is np.ndarray and fs.dtype == np.int64 and fs.shape == (n,)
                    and fs.flags.c_contiguous and fs.flags.aligned and not np.may_share_memory(fs, first)):
                repeated_ranges = getattr(_native(), "xdem_short_repeats", repeated_ranges)
            if repeated_ranges is None:
                from ._magic_xdem_kernel import repeated_ranges
            bad = repeated_ranges(fs, first, shots)
        elif indexed:
            from ._magic_xdem_kernel import repeated_lines
            bad = repeated_lines(fs, fl, shots, len(p))
        else:
            if ranges:
                if lines >= 4096 and exact and lines * shots < 2 ** 62 and n * lines.bit_length() <= lines:
                    # The right side skips repeated ends from empty lines.
                    fl = first[1:].searchsorted(np.arange(n, dtype=np.int64), side="right").astype(np.int64, copy=False)
                elif exact and counts.dtype == np.uint8 and lines <= 1 << 31:
                    # repeat widens byte counts to intp. Keep its temporary line IDs narrow.
                    fl = np.repeat(np.arange(lines, dtype=np.int32), counts)
                else:
                    fl = np.repeat(np.arange(len(p), dtype=np.int64), counts)
            bounded = len(p) * shots < 2 ** 62
            if type(rng) is np.random.Generator and type(shots) is int and bounded:
                # A repeated key identifies both the collision and its line.
                # Sort only the scratch keys, never the original draw order.
                keys = np.multiply(fl, shots, dtype=np.int64)
                keys += fs
                keys.sort()
                bad = keys[1:][keys[1:] == keys[:-1]] // shots
            else:
                order = np.argsort(fl * shots + fs) if bounded else np.lexsort((fs, fl))
                repeat = (fl[order[1:]] == fl[order[:-1]]) & (fs[order[1:]] == fs[order[:-1]])
                bad = fl[order[1:][repeat]]
            if len(bad) > 1:
                # Both orderings already group repeats by line.
                bad = bad[np.r_[True, bad[1:] != bad[:-1]]]
        if len(bad):
            if not ranges:
                first = np.r_[0, np.cumsum(counts)]
            if counts is None or (type(rng) is np.random.Generator and len(bad) >= 16):
                choice = rng.choice
                for start, end in zip(first[bad].tolist(), first[1:][bad].tolist()):
                    fs[start:end] = choice(shots, size=end - start, replace=False)
            else:
                for i in bad.tolist():
                    fs[first[i]:first[i + 1]] = rng.choice(shots, size=int(counts[i]), replace=False)
    return fs, first if ranges else fl


def _g17(x: float) -> str:
    return "0" if x == 0.0 else "%.17g" % x


def _mask_of(postselect, num_detectors: int):
    """A postselect argument as a bool mask over the detectors, or None, with xtim's rules and refusals."""
    if postselect is None:
        return None
    arr = np.asarray(postselect)
    if arr.dtype == bool:
        if arr.ndim != 1:
            raise ValueError("postselect: expected a 1-D boolean mask of length num_detectors or a sequence of "
                             "detector indices")
        if arr.shape[0] != num_detectors:
            raise ValueError(f"postselect: a boolean mask needs {num_detectors} entries (got {arr.shape[0]})")
        return arr
    if arr.size == 0:
        return np.zeros(num_detectors, dtype=bool)
    if not np.issubdtype(arr.dtype, np.integer) or arr.ndim != 1:
        raise ValueError("postselect: expected a boolean mask or integer detector indices")
    mask = np.zeros(num_detectors, dtype=bool)
    hint = " (a non-bool array is read as detector indices; pass a 0/1 mask as dtype=bool)"
    for i in arr.tolist():
        if not 0 <= i < num_detectors:
            raise ValueError(f"postselect: detector index {i} out of range [0, {num_detectors}){hint}")
        if mask[i]:
            raise ValueError(f"postselect: duplicate detector index {i}{hint}")
        mask[i] = True
    return mask


def _half_weight_solution(kappas: list) -> int:
    """
    A vector y over the odd axes with y . s = |s| / 2 mod 2 for every s in the radical of L.

    L is the set of combinations s of the rows kappa (one per odd axis) that sum to zero, rad L the
    vectors of L orthogonal to all of L (section 19.5 of `MAGIC.md`). Returned as an int bitset over
    the positions of the rows.
    """
    # a basis of L: the left kernel of the rows, by elimination with tracked combinations
    basis: dict = {}
    kernel = []
    for i, row in enumerate(kappas):
        v, comb = row, 1 << i
        while v:
            low = v & -v
            found = basis.get(low)
            if found is None:
                break
            v ^= found[0]
            comb ^= found[1]
        if v:
            basis[v & -v] = (v, comb)
        else:
            kernel.append(comb)
    if not kernel:
        return 0
    # the radical: combinations of the kernel basis orthogonal to every kernel vector
    k = len(kernel)
    gram = [sum(1 << j for j in range(k) if (kernel[i] & kernel[j]).bit_count() & 1) for i in range(k)]
    # null space of the symmetric Gram matrix over F_2
    rows: dict = {}
    nulls = []
    for i in range(k):
        v, comb = gram[i], 1 << i
        while v:
            low = v & -v
            found = rows.get(low)
            if found is None:
                break
            v ^= found[0]
            comb ^= found[1]
        if v:
            rows[v & -v] = (v, comb)
        else:
            nulls.append(comb)
    radical = []
    for comb in nulls:
        s = 0
        for j in range(k):
            if (comb >> j) & 1:
                s ^= kernel[j]
        radical.append(s)
    # y with y . s = |s| / 2 on a reduced basis of the radical: put the pivot of each s with |s|/2 odd
    red = _rref_bits(radical)
    y = 0
    for s in red:
        if (s.bit_count() // 2) & 1:
            y |= s & -s
    return y


# ------------------------------------------------------------------------------ reading
# The reader follows xtim's (`Reader` in cpp/src/xdem_file.cpp at 112136d): the same rules, in the same
# order, and the same refusal texts, so a file that one refuses the other refuses with the same message.
_INT_MAX = 2**31 - 1
# A file whose repeat blocks unroll to more lines is refused: reading it would run until memory ends.
MAX_LINES = 10 ** 8
_WS = " \t"
_LINE_FIELDS = ("x", "rot", "late")
_AXIS_FIELDS = ("sign", "img", "gauge", "hidden")
_COUNT = r"(0|[1-9][0-9]{0,9})"
_HEADER = re.compile(rf"xdem 1 detectors {_COUNT} observables {_COUNT} gauge {_COUNT} hidden {_COUNT} tc {_COUNT}")
_HEAD = re.compile(r"([A-Za-z0-9_]+)(?:\[([^\]]*)\])?(?:\(([^)]*)\))?(?=[ \t]|$)")
_NUMBER = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_ABSORBED = re.compile(r"^#\s*xdem absorbed faults=(\d+) mass=(\S+)$")


class _Restart(Exception):
    """A one-pass read met what it does not take (a repeat block, a refusal): the full reader reads the file again."""


class _BadMetadata(Exception):
    """Only metadata conversion failures, not ValueErrors from line constructors."""


def _refuse(no: int, msg: str):
    raise XdemError(f"xdem: line {no}: {msg}")


def _body(raw: str) -> str:
    """One line as xtim reads it: no line end, indent or comment (a '#' outside a [tag]), and '' when blank."""
    if raw.endswith("\n"):
        raw = raw[:-1]
    if raw.endswith("\r"):
        raw = raw[:-1]
    s = raw.lstrip(" \t")
    if "#" in s:
        in_tag = False
        for i, ch in enumerate(s):
            if ch == "[":
                in_tag = True
            elif ch == "]":
                in_tag = False
            elif ch == "#" and not in_tag:
                s = s[:i].rstrip(" \t")
                break
    return s if s.strip(" \t") else ""


def _split(s: str) -> list:
    """The tokens of s, separated by spaces and tabs as xtim splits them."""
    if s.isascii() and s.isprintable():   # no tab or other control character: str.split splits on spaces only
        return s.split()
    return [t for t in re.split(r"[ \t]+", s) if t]


def _spacing(no: int, body: str) -> None:
    """xtim's canonical spacing of the header, the axis lines and the error lines with fields."""
    tab, double = body.find("\t"), body.find("  ")
    if tab >= 0 and (double < 0 or tab < double):
        _refuse(no, "tab (tokens are separated by single spaces)")
    if double >= 0:
        _refuse(no, "double space")
    if body.endswith(" "):
        _refuse(no, "trailing space")


def _stim_args(args: str):
    """The numbers of a parenthesized argument list by Stim's rule, or None if one is not a real number."""
    if not args.strip(" \t"):
        return []
    out = []
    for part in args.split(","):
        t = part.strip(" \t")
        if not _NUMBER.fullmatch(t):
            return None
        out.append(float(t))
    return out


def _dl(token: str) -> str:
    """Stim's case-blind target prefix: 'D', 'L', or ''."""
    c = token[:1]
    return "D" if c in ("D", "d") else "L" if c in ("L", "l") else ""


def _coordinate(v: float) -> str:
    """A detector coordinate as Stim prints it."""
    return "%.19g" % v


class _Reader:
    """
    xtim's reader of an xdem file or a Stim DEM, on numbered lines.

    `read(items)` takes every (number, body) of the file and unrolls repeat blocks. `start` and `handle`
    take them one at a time for the one-pass `sampler_only` load, which gives up (`_Restart`) on a
    repeat block. `finish` checks the file as a whole and returns the `XdemModel`.
    """

    __slots__ = (
        "compact", "ext", "header_line", "nd", "no", "r", "m", "tc", "shift", "columns",
        "probabilities", "x_ids", "signed_ids", "coord_shift", "coords", "seen_error",
        "max_det", "max_obs", "max_line", "axes", "axis_line", "absorbed", "lines",
        "p", "ptr", "idx", "special", "n_lines", "checks", "_operator_lines",
        "_plain", "_axis", "_error", "_special_targets", "_indices", "_index_sets",
    )

    def __init__(self, compact: bool = False):
        self.compact = compact
        self.ext = False
        self.header_line = 0
        self.nd = self.no = self.r = self.m = self.tc = 0
        self.shift = 0
        self.columns: dict = {}
        self.probabilities: dict = {}
        self.x_ids: dict = {}
        self.signed_ids: dict = {}
        self.coord_shift: list = []
        self.coords: dict = {}
        self.seen_error = False
        self.max_det = self.max_obs = -1
        self.max_line = 0
        self.axes: list = []
        self.axis_line: list = []
        self.absorbed = None
        self.lines: list = []
        if compact:
            self.p, self.ptr, self.idx, self.special = array("d"), array("q", [0]), array("q"), {}
            self._special_targets = []
        self.n_lines = 0
        self.checks = None          # (refusal of the header rank, kernel of (kappa | sigma)), made once
        self._operator_lines = array("q")
        self._indices = {}
        self._index_sets = {}

    # -------------------------------------------------------------- numbers
    def int_token(self, digits: str, no: int, what: str, whole: str) -> int:
        if not digits or not (digits.isascii() and digits.isdigit()):
            return -1
        over = len(digits) > 10 or int(digits) > _INT_MAX
        if self.ext and (over or (len(digits) > 1 and digits[0] == "0")):
            _refuse(no, f"non-canonical integer '{digits}'")
        if over:
            _refuse(no, f"{what} '{whole}' exceeds 2^31 - 1")
        return int(digits)

    # -------------------------------------------------------------- the whole file
    def finish_plain(self, buffers, items=None) -> "XdemModel":
        """Build independent mutable lines from the native reader's validated columns."""
        from ._gc import _gc_paused

        expand = getattr(_native(), "plain_xdem_lines", None)
        # These plain lines cannot form cycles. Avoid repeatedly
        # tracing the growing list while constructing its objects.
        with _gc_paused():
            if expand is not None:
                def make_line(p, targets):
                    # A constructor can replace XdemLine for the next row.
                    return XdemLine(p, targets)

                self.lines = expand(*buffers, make_line)
            else:
                p, ptr, idx = (memoryview(buf).cast(fmt) for buf, fmt in zip(buffers, "dqq"))
                start = 0
                for prob, stop in zip(p, ptr):
                    self.lines.append(XdemLine(prob, frozenset(idx[start:stop])))
                    start = stop
        self.n_lines = len(self.lines)
        if not self.ext:
            return XdemModel(self.nd, self.no, tc=self.n_lines, lines=self.lines, extended=False,
                             detector_coords=self.coords)
        # A raw block has one error per physical line. A filtered block
        # already carries the original numbers, including gaps for comments.
        start = self.header_line + 1
        numbers = (range(start, start + self.n_lines) if items is None else
                   (no for no, _ in itertools.islice(items, 1, None)))
        return self.finish(numbers)

    def plain_dem(self, lines: list, parse):
        """Try an unshifted error prefix followed only by readout declarations."""
        end = len(lines) if lines[-1] else len(lines) - 1
        stop = end
        while stop and lines[stop - 1].startswith(("detector(", "detector ", "logical_observable ")):
            stop -= 1
        try:
            for i in range(stop, end):
                self.handle(i + 1, lines[i])
        except XdemError:
            return None  # Replay in file order: an earlier error may be invalid too.
        if self.max_det >= _INT_MAX or self.max_obs >= _INT_MAX:
            return None
        result = parse(tuple(itertools.islice(lines, stop)), self.max_det + 1, self.max_obs + 1)
        if result is None:
            return None
        self.nd, self.no, *buffers = result
        return self.finish_plain(buffers)

    def read(self, items: list) -> "XdemModel":
        first = 0
        if items and _split(items[0][1])[0] == "xdem":
            self.start(*items[0])
            first = 1
            if not self.compact and len(items) > 1 and items[1][1].startswith("error("):
                parse = getattr(_native(), "plain_xdem", None)
                if parse is not None:
                    bodies = tuple(b for _, b in itertools.islice(items, 1, None))
                    buffers = parse(bodies, self.nd, self.no, 0)
                    if buffers is not None:
                        return self.finish_plain(buffers, items)
        return self.read_blocks(items, first)

    def _blocks(self, items: list, first: int) -> tuple[list, list]:
        # blocks: `repeat N {` opens (a line of its own, as Stim writes it), a line `}` closes
        n = len(items)
        count = [-1] * n
        close = [0] * n
        opened: list = []
        # The number of lines of each open block once unrolled, with the whole file first.
        sizes = [0]
        for i in range(first, n):
            no, b = items[i]
            t = b.rstrip(" \t")
            sizes[-1] += 1
            if t == "}":
                if not opened:
                    _refuse(no, "'}' closes no repeat block")
                start = opened.pop()
                close[start] = i
                count[i] = -2
                # An empty block still takes a step per repeat.
                inner = max(sizes.pop(), 1)
                sizes[-1] += count[start] * inner
                if sizes[-1] > MAX_LINES:
                    _refuse(items[start][0], f"the repeat blocks unroll to more than {MAX_LINES} lines")
                continue
            if not t.endswith("{"):
                if "{" in t or "}" in t:
                    _refuse(no, "bad repeat block line (stim writes `repeat N {` and `}` on lines of their own)")
                continue
            head = _HEAD.match(t[:-1])
            if head is None or head.group(1).lower() != "repeat" or head.group(3) is not None:
                _refuse(no, f"bad repeat block header '{t}'")
            if head.group(2) is not None and self.ext:
                _refuse(no, "tags are not part of xdem 1")
            tok = _split(t[:-1][head.end():])
            reps = self.int_token(tok[0], no, "repeat count", tok[0]) if len(tok) == 1 else -1
            if reps < 0:
                _refuse(no, f"bad repeat block header '{t}'")
            count[i] = reps
            opened.append(i)
            sizes.append(0)
        if opened:
            _refuse(items[opened[-1]][0], "repeat block not closed")
        return count, close

    def read_blocks(self, items: list, first: int) -> "XdemModel":
        count, close = self._blocks(items, first)

        def walk(b: int, e: int) -> None:
            i = b
            while i < e:
                if count[i] == -1:
                    self.handle(*items[i])
                elif count[i] >= 0:
                    for _ in range(count[i]):
                        walk(i + 1, close[i])
                    i = close[i]
                i += 1

        walk(first, len(items))
        return self.finish()

    # -------------------------------------------------------------- the header
    def _header_values(self, no: int, body: str) -> list[int]:
        if match := _HEADER.fullmatch(body):
            val = list(map(int, match.groups()))
            if max(val) <= _INT_MAX:
                return val
        # Replay every miss or overflow in the original refusal order.
        _spacing(no, body)
        tok = _split(body)
        if len(tok) < 2:
            _refuse(no, "header field missing (expected the version after 'xdem')")
        v = self.int_token(tok[1], no, "version", tok[1])
        if v < 0:
            _refuse(no, f"unknown xdem version {tok[1]}")
        if v != 1:
            _refuse(no, f"unknown xdem version {v}")
        names = ("detectors", "observables", "gauge", "hidden", "tc")
        val = []
        for f, name in enumerate(names):
            i = 2 + 2 * f
            if i >= len(tok):
                _refuse(no, f"header field missing (expected '{name}')")
            if tok[i] != name:
                _refuse(no, f"header field '{tok[i]}' (expected '{name}')")
            if i + 1 >= len(tok):
                _refuse(no, f"header field '{name}' has no value")
            x = self.int_token(tok[i + 1], no, name, tok[i + 1])
            if x < 0:
                _refuse(no, f"header field '{name}' has a bad value '{tok[i + 1]}'")
            val.append(x)
        if len(tok) > 12:
            _refuse(no, f"header field '{tok[12]}' (expected the end of the line)")
        return val

    def read_absorbed(self, raw: str) -> None:
        if (absorbed := _absorbed_comment(raw)) is not None:
            self.absorbed = absorbed

    def start(self, no: int, body: str) -> None:
        self.ext = True
        self.header_line = no
        val = self._header_values(no, body)
        if val[0] + val[1] > _INT_MAX:
            _refuse(no, f"{val[0] + val[1]} readout columns exceed 2^31 - 1")
        self.nd, self.no, self.r, self.m, self.tc = val
        native = _native()
        if self.compact:
            self._plain = getattr(native, "compact_xdem", None)
        self._axis = getattr(native, "xdem_axis", None)
        self._error = native.XdemErrorReader() if hasattr(native, "XdemErrorReader") else None

    # -------------------------------------------------------------- one line
    def try_axis(self, no: int, body: str) -> bool:
        axis = self._axis(body, len(self.axes), self.nd, self.no, self.r, self.m)
        if axis is None:
            return False
        sign, img, gauge, hidden = axis
        self.axes.append(XdemAxis(sign, frozenset(img), frozenset(gauge), frozenset(hidden)))
        self.axis_line.append(no)
        return True

    def handle(self, no: int, body: str) -> None:
        if (not self.seen_error and self.ext and not self.shift and self._axis is not None
                and body.startswith("axis Q") and self.try_axis(no, body)):
            return
        if self.axes and not self.shift and self._error is not None:
            fields = self._error(body, self.nd, self.no, len(self.axes))
            if fields is not None:
                p, targets, x, rot, late = fields
                return self._add_error(no, p, targets, x, rot, late)
        # Only reuse exact tokens validated by error() in this file. A miss (including
        # a field or separator) leaves the whole line to the usual parser.
        if self.probabilities and body.startswith("error("):
            tokens = _split(body)
            p = self.probabilities.get(tokens[0])
            if p is not None:
                targets = set()
                for token in tokens[1:]:
                    col = self.columns.get(token)
                    if col is None:
                        break
                    if col in targets:
                        targets.remove(col)
                    else:
                        targets.add(col)
                else:
                    return self.plain(no, p, targets)
        head = _HEAD.match(body)
        if head is None:
            _refuse(no, f"unparseable line '{body}'")
        name, tag, args = head.group(1), head.group(2), head.group(3)
        rest = body[head.end():]
        if name == "xdem":
            _refuse(no, "an xdem header is only valid as the first line")
        low = name.lower()
        if low == "error":
            return self.error(no, body, name, tag, args, rest)
        if low == "axis":
            if name != "axis":
                _refuse(no, f"instruction '{name}' (xdem spells it 'axis')")
            return self.axis(no, body, tag, args, rest)
        if tag is not None and self.ext:
            _refuse(no, "tags are not part of xdem 1")
        tok = _split(rest)
        numbers = None
        if args is not None:
            numbers = _stim_args(args)
            if numbers is None:
                _refuse(no, f"bad argument '{args}' (not a real number)")
        if low == "detector":
            if len(tok) != 1:
                _refuse(no, f"detector takes exactly 1 target, got {len(tok)}")
            k = tok[0]
            j = self.int_token(k[1:], no, "detector", k) if len(k) > 1 and _dl(k) == "D" else -1
            if j < 0:
                _refuse(no, f"bad detector target '{k}'")
            d = j + self.shift
            if self.ext and d >= self.nd:
                _refuse(no, f"declares detector D{d} (header: {self.nd} detectors)")
            if d > self.max_det:
                self.max_det, self.max_line = d, no
            if numbers and not self.ext:
                shift = self.coord_shift
                self.coords[d] = ", ".join(_coordinate(c + (shift[i] if i < len(shift) else 0.0))
                                           for i, c in enumerate(numbers))
        elif low == "logical_observable":
            if args is not None:
                _refuse(no, "logical_observable takes no arguments")
            if len(tok) != 1:
                _refuse(no, f"logical_observable takes exactly 1 target, got {len(tok)}")
            k = tok[0]
            j = self.int_token(k[1:], no, "observable", k) if len(k) > 1 and _dl(k) == "L" else -1
            if j < 0:
                _refuse(no, f"bad logical_observable target '{k}'")
            if self.ext and j >= self.no:
                _refuse(no, f"declares observable L{j} (header: {self.no} observables)")
            if j > self.max_obs:
                self.max_obs, self.max_line = j, no
        elif low == "shift_detectors":
            if len(tok) != 1:
                _refuse(no, "shift_detectors needs exactly one target")
            k = self.int_token(tok[0], no, "shift_detectors target", tok[0])
            if k < 0:
                _refuse(no, f"bad shift_detectors target '{tok[0]}'")
            self.shift = min(self.shift + k, _INT_MAX)
            self.columns.clear()
            for i, c in enumerate(numbers or []):
                if i < len(self.coord_shift):
                    self.coord_shift[i] += c
                else:
                    self.coord_shift.append(c)
        else:
            _refuse(no, f"unknown instruction '{name}'")

    def axis(self, no: int, body: str, tag, args, rest: str) -> None:
        if not self.ext:
            _refuse(no, "axis line in a file with no xdem header")
        if self.seen_error:
            _refuse(no, "axis line after the first error line")
        _spacing(no, body)
        if tag is not None:
            _refuse(no, "tags are not part of xdem 1")
        if args is not None:
            _refuse(no, "an axis line takes no arguments")
        tok = _split(rest)
        if not tok:
            _refuse(no, "axis line without an axis id")
        ident = tok[0]
        a = self.int_token(ident[1:], no, "axis id", ident) if len(ident) > 1 and ident[0] == "Q" else -1
        if a < 0:
            _refuse(no, f"bad axis id '{ident}'")
        if a != len(self.axes):
            _refuse(no, f"axis Q{a} out of order (expected Q{len(self.axes)})")
        sign, fields = 0, ([], [], [])
        cur, nxt, cnt, prev = -1, 0, 0, -1

        def close():
            if cur == 0 and cnt == 0:
                _refuse(no, "sign takes only '-'")
            if cur > 0 and cnt == 0:
                _refuse(no, f"empty {_AXIS_FIELDS[cur]} field")

        for k in tok[1:]:
            if k in _AXIS_FIELDS:
                close()
                kw = _AXIS_FIELDS.index(k)
                if kw < nxt:
                    _refuse(no, f"{k} field out of order (the fields are sign, img, gauge, hidden, each at most once)")
                cur, nxt, cnt, prev = kw, kw + 1, 0, -1
                continue
            if cur < 0:
                _refuse(no, f"unknown axis field '{k}'")
            if cur == 0:
                if k != "-" or cnt:
                    _refuse(no, "sign takes only '-'")
                sign = 1
                cnt += 1
                continue
            if cur == 1:
                j = self.int_token(k[1:], no, "img index", k) if len(k) > 1 and k[0] in ("D", "L") else -1
                if j < 0:
                    _refuse(no, f"img token '{k}'")
                if k[0] == "D":
                    if j + self.shift >= self.nd:
                        _refuse(no, f"undeclared detector D{j + self.shift} (header: {self.nd} detectors)")
                    col = j + self.shift
                else:
                    if j >= self.no:
                        _refuse(no, f"undeclared observable L{j} (header: {self.no} observables)")
                    col = self.nd + j
            else:
                want = "g" if cur == 2 else "h"
                q = self.int_token(k[1:], no, _AXIS_FIELDS[cur], k) if len(k) > 1 and k[0] == want else -1
                if q < 0:
                    _refuse(no, f"{_AXIS_FIELDS[cur]} token '{k}'")
                if cur == 2 and q >= self.r:
                    _refuse(no, f"gauge qubit {k} out of range (header: gauge {self.r})")
                if cur == 3 and q >= self.m:
                    _refuse(no, f"hidden-syndrome qubit {k} out of range (header: hidden {self.m})")
                col = q
            if col == prev:
                _refuse(no, f"duplicate {k} in {_AXIS_FIELDS[cur]} field")
            if col < prev:
                _refuse(no, f"unsorted {_AXIS_FIELDS[cur]} field")
            prev = col
            cnt += 1
            fields[cur - 1].append(col)
        close()
        if not any(fields):
            _refuse(no, f"axis Q{a} has no qubit")
        self.axes.append(XdemAxis(sign, frozenset(fields[0]), frozenset(fields[1]), frozenset(fields[2])))
        self.axis_line.append(no)

    def plain(self, no: int, p: float, targets: set) -> None:
        self.seen_error = True
        if self.compact:
            self.p.append(p)
            self.idx.extend(sorted(targets))
            self.ptr.append(len(self.idx))
        else:
            line = XdemLine(p, frozenset(targets))
            if self.ext:
                self._operator_lines.append(no)
            self.lines.append(line)
        self.n_lines += 1

    def error(self, no: int, body: str, name: str, tag, args, rest: str) -> None:
        if tag is not None and self.ext:
            _refuse(no, "tags are not part of xdem 1")
        if args is None:
            _refuse(no, "error instruction needs exactly one probability")
        simple = _NUMBER.fullmatch(args)
        numbers = [float(args)] if simple else _stim_args(args)
        if numbers is None or len(numbers) != 1:
            _refuse(no, f"bad error probability '{args}' (error instruction needs exactly one probability)")
        p = numbers[0]
        if not 0.0 <= p <= 1.0:
            _refuse(no, f"error probability {args.strip(_WS)} outside [0, 1]")
        tok = _split(rest)
        nt = 0
        for k in tok:
            if k in _LINE_FIELDS:
                break
            nt += 1
        if nt < len(tok):
            if not self.ext:
                _refuse(no, "x/rot/late field in a file with no xdem header")
            if name != "error":
                _refuse(no, f"instruction '{name}' (xdem spells it 'error')")
            _spacing(no, body)
        targets: set = set()
        ext, shift, nd, n_obs = self.ext, self.shift, self.nd, self.no
        for t in range(nt):
            k = tok[t]
            if k == "^":
                if t == 0 or t + 1 == nt:
                    _refuse(no, "a separator (^) is the first or last target of the error instruction")
                if tok[t - 1] == "^":
                    _refuse(no, "adjacent separators (^ ^) in the error instruction")
                continue
            c = k[0]
            pre = "D" if c == "D" or c == "d" else "L" if c == "L" or c == "l" else ""
            digits = k[1:]
            if pre and 0 < len(digits) <= 9 and digits.isdigit() and digits.isascii() and \
                    (digits[0] != "0" or len(digits) == 1):
                j = int(digits)
            else:
                j = self.int_token(digits, no, "target", k) if len(k) > 1 and pre else -1
                if j < 0:
                    _refuse(no, f"bad error target '{k}'")
            if pre == "D":
                col = j + shift
                if ext and col >= nd:
                    _refuse(no, f"undeclared detector D{col} (header: {nd} detectors)")
                if col > self.max_det:
                    self.max_det, self.max_line = col, no
            else:
                if ext and j >= n_obs:
                    _refuse(no, f"undeclared observable L{j} (header: {n_obs} observables)")
                if j > self.max_obs:
                    self.max_obs, self.max_line = j, no
                col = nd + j if ext else -1 - j     # a plain file's observables wait for the number of detectors
            if ext and not self.axes and len(self.columns) < 16384:
                self.columns[k] = col
            if col in targets:
                targets.remove(col)
            else:
                targets.add(col)
        if nt == len(tok):   # no field: a plain line
            if ext and not self.axes and len(self.probabilities) < 256 and len(args) <= 64:
                self.probabilities[f"error({args})"] = p
            return self.plain(no, p, targets)
        x: list = []
        rot: dict = {}
        late: dict = {}
        cur, nxt, cnt, prev = -1, 0, 0, -1
        n_axes = len(self.axes)
        for t in range(nt, len(tok)):
            k = tok[t]
            if k in _LINE_FIELDS:
                if cur >= 0 and cnt == 0:
                    _refuse(no, f"empty {_LINE_FIELDS[cur]} field")
                kw = _LINE_FIELDS.index(k)
                if kw < nxt:
                    _refuse(no, f"{k} field out of order (the fields are x, rot, late, each at most once)")
                cur, nxt, cnt, prev = kw, kw + 1, 0, -1
                ids = self.x_ids if cur == 0 else self.signed_ids
                continue
            a = ids.get(k)
            if a is None:
                if cur == 0:
                    a = self.int_token(k[1:], no, "axis id", k) if len(k) > 1 and k[0] == "Q" else -1
                else:
                    a = self.int_token(k[2:], no, "axis id", k) if len(k) > 2 and k[0] in "+-" and k[1] == "Q" else -1
                if a < 0:
                    _refuse(no, f"{_LINE_FIELDS[cur]} token '{k}'")
                if a >= n_axes:
                    _refuse(no, f"undeclared axis Q{a}")
                ids[k] = a
            if a == prev:
                _refuse(no, f"axis Q{a} repeated in {_LINE_FIELDS[cur]}")
            if a < prev:
                _refuse(no, f"unsorted {_LINE_FIELDS[cur]} field")
            prev = a
            cnt += 1
            if cur == 0:
                x.append(a)
            else:
                (rot if cur == 1 else late)[a] = 1 if k[0] == "+" else -1
        if cur >= 0 and cnt == 0:
            _refuse(no, f"empty {_LINE_FIELDS[cur]} field")
        self._add_error(no, p, targets, x, rot, late)

    def _compact_line(self, p, targets, x, rot, late):
        # Scalar and batched constructors receive immutable targets in file order.
        self._special_targets.append(targets)
        return XdemLine(p, targets, x, rot, late)

    def _add_error(self, no, p, targets, x, rot, late):
        self.seen_error = True
        if not self.compact or x or rot or late:
            make_line = self._compact_line if self.compact else XdemLine
            line = make_line(p, frozenset(targets), frozenset(x), rot, late)
            if self.ext:
                self._operator_lines.append(no)
            if self.compact:
                self.special[len(self.p)] = line
            else:
                self.lines.append(line)
        if self.compact:
            self.p.append(p)
            # Native targets are already strictly increasing; Python reduces parity in a set.
            self.idx.extend(targets if isinstance(targets, list) else sorted(targets))
            self.ptr.append(len(self.idx))
        self.n_lines += 1

    # -------------------------------------------------------------- the checks of the whole file
    def make_checks(self) -> None:
        """xtim's two checks on the axes (its check_header_rank and the kernel of check_operators)."""
        if 4 <= len(self.axes) <= 128 and self.nd + self.no <= 128 and max(self.r, self.m) <= 64:
            solve = getattr(_native(), "xdem_axis_kernel", None)
            if solve is not None:
                relations = solve(tuple(self.axes))
                if relations is not None:
                    self.checks = (None, relations)
                    return
        rank_refusal = None
        rows: dict = {}
        hidden_rows: dict = {}
        kernel = []
        # Gauge pivots come before every hidden pivot. Carry the hidden
        # bits through the rank check, then reduce only the residual.
        for a, ax in enumerate(self.axes):
            key, carried, comb = _bits(ax.gauge), _bits(ax.img), 1 << a
            hidden = _bits(ax.hidden)
            while key:
                low = key & -key
                row = rows.get(low)
                if row is None:
                    rows[low] = (key, carried, comb, hidden)
                    break
                key, carried, comb = key ^ row[0], carried ^ row[1], comb ^ row[2]
                hidden ^= row[3]
            if key:
                continue
            if carried and rank_refusal is None:
                rank_refusal = (self.axis_line[a], "header: rank[img | kappa] != rank kappa (axes "
                                f"{_axis_list(comb)}: kappa sums to 0, img does not)")
            while hidden:
                low = hidden & -hidden
                row = hidden_rows.get(low)
                if row is None:
                    hidden_rows[low] = (hidden, comb)
                    break
                hidden, comb = hidden ^ row[0], comb ^ row[1]
            if not hidden:
                kernel.append(comb)
        self.checks = (rank_refusal, kernel)

    def _index(self, value) -> int:
        if type(value) is int:
            return value
        # A callback's __index__ can change on a second call. Keep the object
        # alive and use identity, not user-defined equality, across both checks.
        key = id(value)
        if key not in self._indices:
            self._indices[key] = (value, operator.index(value))
        return self._indices[key][1]

    def _index_set(self, values, no=None) -> frozenset:
        if no is None and type(values) is frozenset and (not values or _all_ints(values)):
            return values
        # Cache only the values, never a bounds verdict: one callback object
        # can supply both readout and axis indices. Custom iterators can be one-shot.
        key = id(values)
        cached = self._index_sets.get(key)
        source = cached[1] if cached is not None else map(self._index, values)
        indices = []
        for a in source:
            if no is not None and not 0 <= a < len(self.axes):
                _refuse(no, f"undeclared axis Q{a}")
            indices.append(a)
        if cached is None and type(values) not in (set, list):
            self._index_sets[key] = (values, indices)
        return frozenset(indices)

    def check_operator(self, no: int, x: frozenset) -> None:
        """Whether an x field solves (kappa | sigma) . chi = tau: tau is even on every relation of the rows."""
        tau = 0
        n_axes = len(self.axes)
        for a in x:
            if not 0 <= a < n_axes:
                _refuse(no, f"undeclared axis Q{a}")
            tau |= 1 << operator.index(a)
        for comb in self.checks[1]:
            if (comb & tau).bit_count() & 1:
                _refuse(no, "x field is not an operator (it anticommutes with an odd number of the axes "
                            f"{_axis_list(comb)}, whose gauge and hidden-syndrome parts sum to 0)")

    def check_operators(self, first: dict) -> None:
        """Check distinct final X fields in order of first use."""
        kernel = self.checks[1]
        if not kernel or len(first) < 32 or len(kernel) > 64:
            for x, no in first.items():
                self.check_operator(no, x)
            return
        # Transpose up to 64 relations so one XOR per axis tests all of them.
        columns = [0] * len(self.axes)
        for j, row in enumerate(kernel):
            while row:
                bit = row & -row
                columns[bit.bit_length() - 1] |= 1 << j
                row ^= bit
        for x, no in first.items():
            syndrome = 0
            for a in x:
                if not 0 <= a < len(columns):
                    _refuse(no, f"undeclared axis Q{a}")
                syndrome ^= columns[a]
            if syndrome:
                self.check_operator(no, x)

    def _check_final_operators(self, numbers) -> None:
        # Later constructors can invalidate or repair an earlier row. Keep
        # its physical line number, not a verdict about the original value.
        records = self.special.values() if self.compact else self.lines
        first = {}
        n_axes = len(self.axes)
        for no, line in zip(numbers, records, strict=True):
            x = line.x
            if type(x) is not frozenset or (x and not _all_ints(x)):
                # A later iterator or index callback must not mask an earlier refusal.
                self.check_operators(first)
                first.clear()
                x = self._index_set(x, no)
            if x:
                first.setdefault(x, no)
                if len(first) == 4096:
                    self.check_operators(first)
                    first.clear()
            if line.rot or line.late:
                for a in itertools.chain(line.rot, line.late):
                    if type(a) is not int:
                        self.check_operators(first)
                        first.clear()
                        a = self._index(a)
                    if not 0 <= a < n_axes:
                        # An earlier X refusal takes precedence over this rotation.
                        self.check_operators(first)
                        _refuse(no, f"undeclared axis Q{a}")
        self.check_operators(first)

    def _sync_special_columns(self) -> None:
        """A constructor can change its line or a previously constructed line."""
        edits = {}
        for (i, constructed), original in zip(self.special.items(), self._special_targets, strict=True):
            self.p[i] = constructed.p
            line = self.special[i] = _stored_line(constructed, self.p[i], self)
            if line.targets is original:
                continue
            targets = sorted(line.targets)
            if targets and (targets[0] < 0 or targets[-1] >= self.nd + self.no):
                raise XdemError(f"xdem: error {i} has a constructed target outside the readout")
            edits[i] = targets
        if not edits:
            return
        # Rebuild once, copying runs of unchanged targets without materializing plain lines.
        ptr = np.frombuffer(self.ptr, dtype=np.int64)
        counts = np.diff(ptr)
        idx = array("q")
        start = 0
        for i, targets in sorted(edits.items()):
            idx.extend(self.idx[start:self.ptr[i]])
            idx.extend(targets)
            counts[i] = len(targets)
            start = self.ptr[i + 1]
        idx.extend(self.idx[start:])
        self.idx = idx
        np.cumsum(counts, out=ptr[1:])

    def finish(self, plain_numbers=None) -> "XdemModel":
        n = self.n_lines
        if self.ext:
            if self.tc > n:
                _refuse(self.header_line, f"tc {self.tc} out of range (the file has {n} error lines)")
            if self.axes or not self.compact:
                if self.checks is None:
                    self.make_checks()
                if self.checks[0] is not None:
                    _refuse(*self.checks[0])
                self._check_final_operators(self._operator_lines if plain_numbers is None else plain_numbers)
            if self.compact:
                if self.special:
                    self._sync_special_columns()
                    # Probability conversion and mapping.items() can supply
                    # different axes. Check the actual private copies too.
                    self._check_final_operators(self._operator_lines)
                lines = _LineTable(np.frombuffer(self.p, dtype=np.float64) if self.p else np.zeros(0),
                                   np.frombuffer(self.ptr, dtype=np.int64),
                                   np.frombuffer(self.idx, dtype=np.int64) if self.idx
                                   else np.zeros(0, dtype=np.int64), self.special)
            else:
                lines = self.lines
            return XdemModel(self.nd, self.no, self.r, self.m, self.tc, self.axes, lines,
                             extended=True, absorbed=self.absorbed)
        nd, no = self.max_det + 1, self.max_obs + 1
        if nd + no > _INT_MAX:
            _refuse(self.max_line, f"{nd + no} readout columns exceed 2^31 - 1")
        lines = [XdemLine(line.p, frozenset(t if t >= 0 else nd - 1 - t for t in line.targets)) for line in self.lines]
        return XdemModel(nd, no, tc=n, lines=lines, extended=False, detector_coords=self.coords)


def _axis_list(comb: int) -> str:
    return " ".join(f"Q{a}" for a in range(comb.bit_length()) if (comb >> a) & 1)


def _items(lines, reader: _Reader) -> list:
    """(number, body) of every line that is not blank, and the `# xdem absorbed` comment into the reader."""
    out = []
    for no, raw in enumerate(lines, start=1):
        body = _body(raw)
        if body:
            out.append((no, body))
        elif "xdem absorbed" in raw:
            reader.read_absorbed(raw)
    return out


# ------------------------------------------------------------------------------ the native reader
def _absorbed_comment(raw: str):
    """(N, mass) of a `# xdem absorbed` comment, or None for another comment."""
    if match := _ABSORBED.match(raw.strip()):
        try:
            return int(match.group(1)), float(match.group(2))
        except ValueError as error:
            raise XdemError(f"xdem: comment {raw.strip()[:80]!r}: {error}") from None
    return None


# The native reader and writer build and read the objects of a model themselves. They run only
# while nothing that they would pass by has been replaced: the classes, their hooks, the reader
# and, for reading a file, `open`.
_PLAIN = (XdemLine, XdemLine.__init__, XdemAxis, XdemAxis.__init__, XdemModel, XdemModel.__init__,
          _LineTable, _Reader, _Reader.handle)


def _unhooked() -> bool:
    """Whether the classes, their hooks and the reader are as this module defines them."""
    return not ((XdemLine, XdemLine.__init__, XdemAxis, XdemAxis.__init__, XdemModel, XdemModel.__init__,
                _LineTable, _Reader, _Reader.handle) != _PLAIN
            or XdemLine.__setattr__ is not object.__setattr__ or XdemLine.__new__ is not object.__new__
            or XdemAxis.__getattribute__ is not object.__getattribute__
            or XdemModel.__getattribute__ is not object.__getattribute__)


# What the native answers to the first questions of a model repeat.
_REPEATED = (_fired, _half_weight_solution, XdemModel._law_bits, XdemModel._composite, XdemModel._bitsets,
             XdemModel._arrays, np.random.default_rng, np.random.SeedSequence)


def _replaced() -> bool:
    return (_fired, _half_weight_solution, XdemModel._law_bits, XdemModel._composite, XdemModel._bitsets,
            XdemModel._arrays, np.random.default_rng, np.random.SeedSequence) != _REPEATED


def _native_read():
    """sdim._native's xdem_read, or None when the Python reader must run."""
    read = getattr(_native(), "xdem_read", None)
    return None if read is None or "open" in globals() or not _unhooked() else read


def _from_bytes(read, data: bytes, sampler_only: bool):
    """The model of a file that the native reader takes, or None for the Python reader."""
    found = read(data)
    if found is None:
        return None
    (extended, nd, no, gauge, hidden, tc), axes, comments, p, ptr, idx, special, coords = found
    absorbed = None
    for raw in comments:
        try:
            absorbed = _absorbed_comment(raw) or absorbed
        except XdemError:
            return None   # the Python reader reports it, in its own order
    # The axes and lines are made when first looked at, maybe inside _without_native(), so take
    # the functions now.
    native = _native()
    make = native.xdem_lines
    model = object.__new__(XdemModel)
    state = model.__dict__
    # What the first shot, law and count are answered from while the model is as read.
    state["_flat"] = p, ptr, idx, special, axes[1], nd, no
    state["num_detectors"], state["num_observables"] = nd, no
    state["num_gauge"], state["num_hidden"] = gauge, hidden
    state["tc"] = tc if extended else len(p)
    n_axes, packed = axes
    if n_axes:
        state["_unmade_axes"] = partial(_make_axes, native.xdem_axes, packed), n_axes
    else:
        state["axes"] = []
    if sampler_only and extended:
        state["lines"] = (_LineTable(p, ptr, idx, {}) if special is None else
                          _LineTable._deferred(p, ptr, idx, partial(_make_lines, make, p, ptr, idx, special, False)))
    else:
        state["_unmade_lines"] = partial(_make_lines, make, p, ptr, idx, special, True), len(p)
    state["extended"] = extended
    state["absorbed"], state["detector_coords"] = absorbed if extended else None, coords
    return model


def _make_axes(make, packed):
    """sdim._native's xdem_axes: the list of `XdemAxis`."""
    from ._gc import _gc_paused

    with _gc_paused():
        return make(packed, _PLAIN[2])


def _make_lines(make, p, ptr, idx, special, every):
    """sdim._native's xdem_lines: every line in a list, or only the special ones in a dict."""
    from ._gc import _gc_paused

    with _gc_paused():
        return make(p, ptr, idx, special, _PLAIN[0], every)


_OPEN_FLAGS = os.O_RDONLY | getattr(os, "O_BINARY", 0)
# A `sampler_only` load of a larger file reads it in blocks, so its text is never held whole.
_WHOLE_FILE = 1 << 25


def _read_rest(fd: int, path: str, chunks: list) -> bytes:
    """`chunks` and everything left in the file."""
    try:
        while chunk := os.read(fd, 1 << 16 if len(chunks) < 2 else 1 << 24):
            chunks.append(chunk)
    except IsADirectoryError as error:
        raise IsADirectoryError(error.errno, error.strerror, path) from None
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _decode(data: bytes) -> str:
    """The text of a file as text mode reads it."""
    text = data.decode("utf-8")
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text


def _load_path(read, path: str, sampler_only: bool) -> XdemModel:
    """`XdemModel.from_file` of a path with the native reader."""
    fd = os.open(path, _OPEN_FLAGS)
    try:
        if not sampler_only:
            data = _read_rest(fd, path, [])
            model = _from_bytes(read, data, False)
            return read_xdem(_decode(data)) if model is None else model
        try:
            first = os.read(fd, 1 << 16)
        except IsADirectoryError as error:
            raise IsADirectoryError(error.errno, error.strerror, path) from None
        if len(first) < 1 << 16 or os.fstat(fd).st_size <= _WHOLE_FILE:
            data = _read_rest(fd, path, [first] if first else [])
            model = _from_bytes(read, data, True)
            if model is not None:
                return model
            try:
                os.lseek(fd, 0, os.SEEK_SET)
            except OSError:   # a pipe: replay what was read
                return _read_stream(StringIO(TextIOWrapper(BytesIO(data), encoding="utf-8").read()))
        else:
            os.lseek(fd, 0, os.SEEK_SET)
        with open(fd, encoding="utf-8", closefd=False) as source:
            return _read_stream(source if source.seekable() else StringIO(source.read()))
    finally:
        os.close(fd)


def read_xdem(text) -> XdemModel:
    """
    Reads an xdem file, or a plain Stim DEM, into an `XdemModel`, by xtim's rules.

    An xdem file starts with `xdem 1 detectors D observables O gauge r hidden m tc t` (comments
    before it are allowed), then the axis lines, then the error lines with their optional `x`,
    `rot` and `late` fields, and Stim's `detector`, `logical_observable`, `shift_detectors` and
    `repeat` lines anywhere after the header (xtim's `docs/xdem.md`, section 2). A file without the
    header is read with Stim's DEM semantics, tags included. Comments are skipped, except the
    `# xdem absorbed` line of an xdem file, which is kept. As xtim, the reader refuses non-canonical
    spellings (fields out of order, unsorted or repeated axes and qubits, a tab or a double space),
    a header whose gauge rows have a relation that does not cancel the readout images
    (rank[img | kappa] != rank kappa), and an `x` field that is no operator. The refusals are xtim's
    texts.

    Args:
        text (str or stim.DetectorErrorModel): The file's text, or a Stim DEM, read through `str`.

    Raises:
        ValueError: For a file that xtim refuses, with xtim's text, and for sdim's own model text,
            naming `MagicDetectorErrorModel.from_text`.
        TypeError: For anything but a str or a `stim.DetectorErrorModel`.
    """
    if type(text).__name__ == "DetectorErrorModel" and type(text).__module__.split(".")[0] == "stim":
        text = str(text)
    if not isinstance(text, str):
        raise TypeError(f"read_xdem expects xdem or DEM text (str) or a stim.DetectorErrorModel, "
                        f"got {type(text).__name__}")
    if type(text) is str and text.isascii() and (read := _native_read()) is not None:
        model = _from_bytes(read, text.encode(), False)
        if model is not None:
            return model
    reader = _Reader()
    # Validate all targets before constructing lines. Comments can carry absorbed metadata.
    if type(text) is str and text.startswith("xdem 1 "):
        end_header = text.find("\n")
        if (end_header >= 0 and text.startswith("error(", end_header + 1)
                and "#" not in text and "\r" not in text):
            native = _native()
            block = getattr(native, "compact_xdem", None)
            parse = getattr(native, "plain_xdem", None)
            if block is not None or parse is not None:
                reader.start(1, _body(text[:end_header]))
                if block is not None:
                    buffers = block(text[end_header + 1:], reader.nd, reader.no, 0)
                else:
                    rows = tuple(text[end_header + 1:].removesuffix("\n").split("\n"))
                    buffers = parse(rows, reader.nd, reader.no, 0)
                    del rows
                if buffers is not None:
                    return reader.finish_plain(buffers)
    lines = text.split("\n")
    if (type(text) is str and lines[0].startswith("error(")
            and not any(c in text for c in "#\r{}")):
        parse = getattr(_native(), "plain_dem", None)
        if parse is not None:
            model = reader.plain_dem(lines, parse)
            if model is not None:
                return model
            reader = _Reader()
    # Metadata errors precede line errors. Check for them before dispatch, not by
    # retrying a failed read that may already have called user constructors.
    if type(text) is str and lines[0].startswith("xdem 1 ") and "{" not in text and "}" not in text:
        if "xdem absorbed" in text:
            for raw in lines:
                if "#" in raw and "xdem absorbed" in raw and not _body(raw):
                    reader.read_absorbed(raw)
        if not reader.ext:
            reader.start(1, _body(lines[0]))
        end = len(lines) if lines[-1] else len(lines) - 1
        _read_flat(reader, itertools.islice(lines, 1, end), 2, end - 1)
        return reader.finish()
    items = _items(lines, reader)
    del lines
    if reader.ext:
        # The header is valid. Keep original line numbers without retrying the full batch.
        return reader.read_blocks(items, 1)
    if items and _split(items[0][1])[0] == "DIMENSION":
        raise XdemError(f"line {items[0][0]}: this is sdim's own model text (qxdem), not an xdem file or a Stim DEM: "
                        "read it with MagicDetectorErrorModel.from_text or read_from_file")
    if not (items and _split(items[0][1])[0] == "xdem"):
        reader.absorbed = None
    return reader.read(items)


def _read_stream(fh) -> XdemModel:
    # A descriptor may start partway through a file. Iteration can disable tell().
    origin = fh.tell()
    reader = None
    metadata_error = None
    for no, raw in enumerate(fh, start=1):
        body = _body(raw)
        if body:
            if body == "xdem" or body.startswith(("xdem ", "xdem\t")):
                try:
                    if reader is None:
                        reader = _Reader(compact=True)
                    reader.start(no, body)
                    if metadata_error is not None:
                        # Decoding the file takes precedence over malformed metadata.
                        for _ in fh:
                            pass
                        raise metadata_error
                    return _read_one_pass(fh, reader)
                except (UnicodeDecodeError, _BadMetadata) as error:
                    # A block read can change the decoder's buffer-relative error position.
                    # Finish decoding line by line before reporting malformed metadata.
                    fh.seek(origin)
                    for _ in fh:
                        pass
                    if isinstance(error, _BadMetadata):
                        raise error.args[0] from None
                    raise
                except XdemError:
                    # The full reader checks metadata and repeat syntax before
                    # handling rows. Preserve that precedence without calling
                    # constructors again or swallowing a constructor's refusal.
                    fh.seek(origin)
                    text = "".join(fh)
                    if "xdem absorbed" in text or "{" in text or "}" in text:
                        reader = _Reader()
                        items = _items(text.split("\n"), reader)
                        reader.start(no, body)
                        reader._blocks(items, 1)
                    raise
                except _Restart:
                    pass
            break
        if "xdem absorbed" in raw and metadata_error is None:
            if reader is None:
                reader = _Reader(compact=True)
            try:
                reader.read_absorbed(raw)
            except ValueError as exc:
                metadata_error = exc
    fh.seek(origin)
    return read_xdem(fh.read())


def _read_one_pass(fh, reader: _Reader) -> XdemModel:
    """Read the compact body after the header and any leading metadata."""
    first_no = reader.header_line
    parse = reader._plain
    if parse is None:
        _read_flat(reader, fh, first_no + 1)
        return reader.finish()
    limit = 1 << 20
    while block := fh.read(limit):
        # A short text read already reached EOF, even without a final newline.
        eof = len(block) < limit
        if not eof:
            block += fh.readline()
        buffers = parse(block, reader.nd, reader.no, len(reader.idx)) if block.startswith("error(") else None
        if buffers is None:
            # Only a plain prefix is independent of shifts and axes.
            batch = block.removesuffix("\n").split("\n")
            while batch:
                _read_flat(reader, batch, first_no + 1, len(batch))
                first_no += len(batch)
                if eof:
                    break
                batch = fh.readlines(limit)
            break
        reader.p.frombytes(buffers[0])
        reader.ptr.frombytes(buffers[1])
        reader.idx.frombytes(buffers[2])
        reader.seen_error = True
        first_no += len(reader.p) - reader.n_lines
        reader.n_lines = len(reader.p)
        if eof:
            break
    return reader.finish()


def _read_flat(reader: _Reader, lines, start: int, count: int = 0) -> None:
    """Read an unrolled body into either the compact arrays or the eager list of lines."""
    lines = iter(lines)
    if not reader.compact:
        # Eager lines are already split on newlines, with repeats ruled out.
        batch = count >= 16 and hasattr(reader._error, "model_batch")
        for no, raw in enumerate(lines, start=start):
            if (batch and start + count - no >= 16 and reader.axes and not reader.shift
                    and raw.startswith("error(")):
                return _read_error_tail(reader, itertools.chain((raw,), lines), no)
            if raw and raw[0] not in " \t" and raw[-1] != "\r" and "#" not in raw:
                reader.handle(no, raw)
            elif body := _body(raw):
                reader.handle(no, body)
        return
    for no, raw in enumerate(lines, start=start):
        # The native axis parser validates the entire line. Replay misses with
        # normal comment, spacing and repeat handling.
        if (not reader.seen_error and reader.ext and not reader.shift and reader._axis is not None
                and raw.startswith("axis Q") and reader.try_axis(no, raw.removesuffix("\n"))):
            continue
        # With axes, the native reader accepts only complete canonical errors.
        # A miss still needs normal comment, whitespace and repeat handling.
        if reader.axes and not reader.shift and reader._error is not None and raw.startswith("error("):
            if start + count - no >= 4 and hasattr(reader._error, "model_batch"):
                return _read_error_tail(reader, itertools.chain((raw,), lines), no)
            fields = reader._error(raw.removesuffix("\n"), reader.nd, reader.no, len(reader.axes))
            if fields is not None:
                p, targets, x, rot, late = fields
                reader._add_error(no, p, targets, x, rot, late)
                continue
        body = _body(raw)
        if not body:
            if "xdem absorbed" in raw:
                try:
                    reader.read_absorbed(raw)
                except ValueError as exc:
                    raise _BadMetadata(exc) from exc
            continue
        if "{" in body or "}" in body:
            raise _Restart
        reader.handle(no, body)


def _read_error_tail(reader: _Reader, lines, start: int) -> None:
    """Batch errors for the current axes. Replay a noncanonical batch in file order."""
    from ._gc import _gc_paused

    def make_line(p, targets, x, rot, late):
        # A constructor can replace XdemLine for the next row.
        return XdemLine(p, targets, x, rot, late)

    while batch := tuple(itertools.islice(lines, 4096)):
        with _gc_paused():
            result = reader._error.model_batch(
                batch, reader.nd, reader.no, len(reader.axes),
                reader._compact_line if reader.compact else make_line,
                reader.compact, reader.n_lines, len(reader.idx) if reader.compact else 0,
            )
        if result is None:
            return _read_flat(reader, itertools.chain(batch, lines), start)
        records, _, p, ends, idx = result
        if reader.compact:
            reader._operator_lines.extend(start + i - reader.n_lines for i in records)
            reader.special.update(records)
            reader.p.frombytes(p)
            reader.ptr.frombytes(ends)
            reader.idx.frombytes(idx)
        else:
            reader._operator_lines.extend(range(start, start + len(batch)))
            reader.lines.extend(records)
        reader.seen_error = True
        reader.n_lines += len(batch)
        start += len(batch)


_PROVENANCE = re.compile(r"^# provenance (?:line (\d+)|none): (.*)$")
_LOCATION = re.compile(r"^(\S+)(?: (\S*))? (\S+) @(\d+)#(\d+) p=(\S+)$")


def read_provenance(text: str) -> dict:
    """
    The provenance comments of a file (`provenance=True`) in the form of xtim's `read_provenance`.

    Returns {line id: [location], None: [location]}, where None holds the channel alternatives that
    no single line carries, and {} for a text without provenance comments. A location is a dict with
    xtim's keys: `kind` ("noise", or "readout" for a measurement flip), `instruction` (the gate's
    name), `qubits` (a tuple of ints, empty for a measurement flip), `pauli` (the alternative, "flip"
    for a measurement flip), `record` (the record of a measurement flip, else None), `source_line`,
    `step` and `p`. In a file that sdim writes, `source_line` is the index of the noise instruction
    in sdim's circuit and `step` is 0, and `pauli` names the alternative by sdim's spelling (`X0`,
    `X0Z1`): xtim writes the circuit's text line and the Pauli word of the instruction's qubits.

    Raises:
        ValueError: For a provenance comment whose location is not in the format.
    """
    out: dict = {}
    for raw in text.splitlines():
        mm = _PROVENANCE.match(raw)
        if not mm:
            continue
        locations = out.setdefault(int(mm.group(1)) if mm.group(1) is not None else None, [])
        for part in mm.group(2).split(" | "):
            loc = _LOCATION.match(part)
            if loc is None:
                raise XdemError(f"bad provenance location {part!r}: expected '<instruction> <qubits> <pauli> "
                                "@<line>#<step> p=<p>'")
            name, qubits, pauli = loc.group(1), loc.group(2) or "", loc.group(3)
            if name == "M" and pauli == "flip" and qubits.startswith("rec"):
                entry = {"kind": "readout", "instruction": "M", "qubits": (), "pauli": "flip",
                         "record": int(qubits[3:])}
            else:
                entry = {"kind": "noise", "instruction": name,
                         "qubits": tuple(int(q) for q in qubits.split(",")) if qubits else (), "pauli": pauli,
                         "record": None}
            entry.update(source_line=int(loc.group(4)), step=int(loc.group(5)), p=float(loc.group(6)))
            locations.append(entry)
    return out


# ------------------------------------------------------------------------------ writing
def _visible(tau_i: frozenset, odd_i: frozenset, tau_j: frozenset, odd_j: frozenset, img: list) -> bool:
    """(23.5): whether swapping two lines changes a law, the readout image of (tau_i & odd_j) ^ (tau_j & odd_i)."""
    acc = 0
    for a in (tau_i & odd_j) ^ (tau_j & odd_i):
        acc ^= img[a]
    return acc != 0


def xdem_from_circuit(circuit, *, require_canonical: bool = False, provenance: bool = False,
                      approximate_disjoint_errors: bool = False, stim_info=None) -> tuple:
    """
    The xdem file of a noisy circuit at q = 2 (section 23.2 of `MAGIC.md`): (XdemModel, provenance or None).

    The axes are sdim's, one per T gate (weight +1 or -1 mod 4), with the rows of the operator model
    of section 5.4: img, the gauge row kappa' over the pivot axes, the hidden row and the sign b'.
    Each mechanism is split into its exact independent lines on the vectors (f, strict tau) that hold
    its whole operator (section 21.6). A line gets the exponent E_g = w_g on each axis of a later gate
    in its strict shift, in `rot` or `late` by the side of t_c of the gate, and lines are merged in
    time order by xtim's rule (23.5). A circuit none of whose lines has an `x` field is written as its
    plain DEM (`detector_error_model_text`), as xtim does.

    Args:
        circuit (Circuit): A noisy circuit at q = 2.
        require_canonical (bool): Refuse a circuit that is not in the canonical form of
            `canonical_report`, when the output is extended.
        provenance (bool): Also return, per line, the channel alternatives it carries: each Pauli of
            each channel once, with its own probability, as xtim lists them.
        approximate_disjoint_errors (bool): Write a channel with no exact split as first-order lines.
        stim_info (StimInfo or None): What `from_stim(..., return_info=True)` returned for the circuit.
            With it, the provenance names the flip of a noisy measurement, which `from_stim` puts on
            its ancilla, as xtim does: `M rec<k> flip` for record k. And a `Y_ERROR`, which
            `from_stim` writes as an X flip between `P_INV` and `P`, reads `Y` as in xtim.

    Raises:
        ValueError: At q > 2 (the qxdem text of `MagicDetectorErrorModel` is the exact file there), for
            a non-canonical circuit with `require_canonical`, and as `operator_model` raises.
    """
    from . import magic
    from ._magic_lines import _add, _high_flip, _key, _rref, alternatives, channel_paulis, first_order_lines, solve_channel
    from .dem import line_probability

    if int(circuit.dimension) != 2:
        raise ValueError(f"the xdem format of xtim is a qubit format, and this circuit has q = {circuit.dimension}. "
                         "At odd q the exact file is the qxdem text of MagicDetectorErrorModel (to_dem(circuit))")
    om = magic.operator_model(circuit, merge=False)
    model = om.model
    an = model.analysis
    nd, n_real, n_axes = int(an.num_detectors), int(an.num_targets), int(an.num_axes)
    weight = [int(w) % 4 for w in np.asarray(an.axis_sign).tolist()]
    gate_time = np.asarray(an.axis_instruction, dtype=np.int64).tolist()
    late_axis = np.asarray(om.late_axis, dtype=bool).tolist()
    tc_instr = int(om.tc_instruction)
    img_bits = [_bits(an.img(g)) for g in range(n_axes)]

    # The lines of each mechanism on the vectors (f, strict tau): targets 0 .. n_real - 1, then axes.
    raw = []      # (time, p, f frozenset, tau frozenset, mechanism)
    approximate = False
    alt_vectors = {}   # mechanism -> [(Pauli word, probability, vector (f, strict tau))]
    for m in range(model.num_mechanisms):
        gate = int(model.source_gate[int(model.source_ptr[m])])
        time = int(model.noise_instruction[gate])
        rows = list(model.rows(m))
        vecs = []
        for r in rows:
            v = {t: 1 for t, y in model.f(r).items() if y % 2}
            for g, y in om.strict_tau(r).items():
                if y % 2:
                    v[n_real + g] = 1
            vecs.append(v)
        # every Pauli of the channel with its vector (f, strict tau): the header and the provenance
        found = []
        paulis = channel_paulis(model, m)
        if paulis is not None:
            for coords, p_pauli, coeffs in paulis:
                v = {}
                for row, c in zip(vecs, coeffs):
                    _add(v, row, int(c), 2)
                found.append((_pauli_word(coords), p_pauli, frozenset(v)))
        else:
            for alt in alternatives(model, m):
                v = {}
                for row, c in zip(vecs, alt.coefficients):
                    _add(v, row, int(c), 2)
                found.append((alt.name, alt.probability, frozenset(v)))
        alt_vectors[m] = found
        table = model.table(m)
        if table is None:
            basis = _rref([v for v in vecs if v], 2)
            k = len(basis)
            if not k:
                continue
            pl = line_probability(float(model.probability[m]), 2, k)
            lines = []
            for c in range(1, 1 << k):
                v: dict = {}
                for i in range(k):
                    if (c >> i) & 1:
                        _add(v, basis[i], 1, 2)
                lines.append((v, pl))
        else:
            shifts: dict = {}
            for coeffs, p in zip(table.coefficients.tolist(), table.probabilities.tolist()):
                v = {}
                for row, c in zip(vecs, coeffs):
                    _add(v, row, int(c), 2)
                if v:
                    shifts[_key(v)] = shifts.get(_key(v), 0.0) + float(p)
            flip = _high_flip(shifts)
            if flip is not None:
                key, p = flip
                f = frozenset(t for t, _ in key if t < n_real)
                tau = frozenset(t - n_real for t, _ in key if t >= n_real)
                raw.append((time, p, f, tau, m))
                continue
            lines = solve_channel(shifts, 2)
            if lines is None:
                if not approximate_disjoint_errors:
                    raise ValueError(f"the channel {model.source(m)} has no exact split into independent lines. Pass "
                                     "approximate_disjoint_errors=True for its first-order lines, as in Stim")
                lines = first_order_lines(shifts, 2)
                approximate = True
        for v, pl in lines:
            f = frozenset(t for t in v if t < n_real)
            tau = frozenset(t - n_real for t in v if t >= n_real)
            raw.append((time, pl / 2, f, tau, m))
    if not any(tau for _, _, _, tau, _ in raw):
        return None, None
    if require_canonical:
        ok, reason = magic.canonical_report(circuit)
        if not ok:
            raise ValueError(f"require_canonical=True: the circuit is not in canonical single-stage form: {reason}")

    # Keys, the side of t_c, and xtim's merge in time order.
    lines: list = []          # [p, targets, tau, rot, late, side, members]
    open_line: dict = {}
    inverted: set = set()
    for time, p, f, tau, m in sorted(raw, key=lambda item: item[0]):
        raw_f = f
        side = time > tc_instr
        rot, late = {}, {}
        for g in tau:
            if gate_time[g] > time:
                e = weight[g]
                if e % 2:
                    (late if late_axis[g] else rot)[g] = 1 if e == 1 else -1
                elif e == 2:
                    f = f ^ frozenset(an.img(g))
        key = (f, tau, tuple(sorted(rot.items())), tuple(sorted(late.items())), side)
        odd = frozenset(rot) | frozenset(late)
        operator = raw_f | frozenset(n_real + g for g in tau)
        i = open_line.get(key)
        if p > 0.5:
            # Keep the certain part separate until the last merge, even if this key closes and reopens.
            inverted.symmetric_difference_update((len(lines) if i is None else i,))
            p = 1 - p
        if i is not None:
            q0 = lines[i][0]
            lines[i][0] = q0 * (1 - p) + p * (1 - q0)
            lines[i][6].append((m, operator))
        else:
            i = len(lines)
            lines.append([p, f, tau, rot, late, side, [(m, operator)]])
            open_line[key] = i
        # this event closes every open line whose swap with it is visible
        for other_key, j in list(open_line.items()):
            if j == i:
                continue
            o_tau, o_odd = lines[j][2], frozenset(lines[j][3]) | frozenset(lines[j][4])
            if _visible(o_tau, o_odd, tau, odd, img_bits):
                del open_line[other_key]
    for i in inverted:
        lines[i][0] = 1 - lines[i][0]
    # A line with no target and no rotation, whose x axes no later line rotates, changes no law (its x only
    # flips the sign of later rotations of those axes). xtim leaves its faults out as absorbed, and so do we.
    rotated_after: set = set()
    keep = [True] * len(lines)
    for i in range(len(lines) - 1, -1, -1):
        _, f, tau, rot, late, _, _ = lines[i]
        if not f and not rot and not late and not (set(tau) & rotated_after):
            keep[i] = False
        rotated_after |= set(rot) | set(late)
    silent = {member for line, k in zip(lines, keep) if not k for member in line[6]}
    lines = [line for line, k in zip(lines, keep) if k]
    tc = sum(1 for line in lines if not line[5])
    axes = []
    for g in range(n_axes):
        axes.append(XdemAxis(int(om.phase[g]) % 2, frozenset(an.img(g)),
                             frozenset(k for k, y in om.kappa(g).items() if y % 2),
                             frozenset(k for k, y in om.hidden(g).items() if y % 2)))
    # Every alternative in time order: (instruction, mechanism or None, name, qudits, word, p, vector). The file
    # leaves out an alternative whose vector (f, strict tau) is zero, and every alternative of a noise gate that
    # the model has no mechanism for: these are its absorbed faults, the header's count and mass.
    entries = []
    for m in range(model.num_mechanisms):
        gate = int(model.source_gate[int(model.source_ptr[m])])
        q0, q1 = (int(x) for x in model.noise_qudits[gate])
        name = model.source(m).split("@")[0]
        for word, p_alt, vec in alt_vectors[m]:
            entries.append((int(model.noise_instruction[gate]), m, name, (q0,) if q1 < 0 else (q0, q1), word, p_alt,
                            vec))
    with_mechanism = {int(model.source_gate[int(model.source_ptr[m])]) for m in range(model.num_mechanisms)}
    missing = [g for g in range(len(model.noise_instruction)) if g not in with_mechanism]
    if missing:
        from .dem import _noise_source

        _, faults = magic._analyze(circuit, True, noise=True)
        noise = faults[0]
        row_of = {int(instr): r for r, instr in enumerate(noise.instruction)}
        for g in missing:
            r = row_of[int(model.noise_instruction[g])]
            qudits, paulis = _noise_paulis(noise, r)
            name = _noise_source(noise.codes[r], noise.channels[r], noise.ir_index[r], noise.q0[r],
                                 noise.q1[r]).split("@")[0]
            for coords, p_alt in paulis:
                entries.append((int(model.noise_instruction[g]), None, name, qudits, _pauli_word(coords), p_alt,
                                frozenset()))
    entries = [e for e in entries if e[5] > 0.0]
    entries.sort(key=lambda e: e[0])
    left_out = [e[5] for e in entries if not e[6] or (e[1], e[6]) in silent]
    out = XdemModel(nd, int(an.num_observables), int(om.num_gauge), int(om.num_hidden), tc, axes,
                    [XdemLine(p, f, tau, rot, late) for p, f, tau, rot, late, _, _ in lines], extended=True,
                    absorbed=(len(left_out), math.fsum(left_out)))
    out.approximate = approximate
    prov = None
    if provenance:
        prov = {None: []}
        where = {}
        for i, (*_, members) in enumerate(lines):
            for m, operator in members:
                where.setdefault((m, operator), i)
        ancilla = getattr(stim_info, "ancilla", None)
        readout = _readout_flips(circuit, ancilla) if ancilla is not None else {}
        y_flips = _y_flips(circuit) if stim_info is not None else set()
        for instr, m, name, qudits, word, p_alt, vec in entries:
            if instr in y_flips and word == "X":
                word = "Y"
            if instr in readout and word == "X":
                loc = f"M rec{readout[instr]} flip @{instr}#0 p={_g17(p_alt)}"
            else:
                loc = f"{name} {','.join(map(str, qudits))} {word} @{instr}#0 p={_g17(p_alt)}"
            i = where.get((m, vec)) if vec and m is not None and (m, vec) not in silent else None
            prov.setdefault(i, []).append(loc)
        if not prov[None]:
            del prov[None]
    return out, prov


def _pauli_word(coords) -> str:
    """The Pauli word of a qubit Pauli given as (x, z) per qubit: I, X, Y or Z for each, as xtim writes it."""
    return "".join("IZXY"[2 * (coords[2 * k] & 1) + (coords[2 * k + 1] & 1)] for k in range(len(coords) // 2))


def _noise_paulis(noise, r: int) -> tuple:
    """
    (qudits, [(coords, probability)]): the Paulis of noise row r of `magic._analyze(..., noise=True)` at q = 2.

    A subgroup row of probability pi on P probes has the 2**P - 1 Paulis of its probes, each with
    pi / 2**P, in xtim's order. A table row has its rows.
    """
    from ._magic_lines import _pauli_order_key

    q0, q1 = int(noise.q0[r]), int(noise.q1[r])
    qudits = (q0,) if q1 < 0 else (q0, q1)
    a, b = int(noise.probe_start[r]), int(noise.probe_start[r + 1])
    where = [2 * qudits.index(int(noise.probe_qudit[k])) + int(noise.probe_kind[k]) for k in range(a, b)]

    def coords(values):
        c = [0] * (2 * len(qudits))
        for k, v in zip(where, values):
            c[k] = int(v) % 2
        return tuple(c)

    table = noise.tables[r]
    if table is not None:
        return qudits, [(coords(c), float(p)) for c, p in zip(table.coefficients.tolist(),
                                                             table.probabilities.tolist())]
    p_each = float(noise.pi[r]) / 2 ** len(where)
    keyed = []
    for values in itertools.product(range(2), repeat=len(where)):
        if any(values):
            c = coords(values)
            keyed.append((tuple(_pauli_order_key(c[2 * i], c[2 * i + 1]) for i in range(len(qudits))), c))
    keyed.sort(key=lambda item: item[0])
    return qudits, [(c, p_each) for _, c in keyed]


def _y_flips(circuit) -> set:
    """
    The instruction indices of the X flips that `from_stim` writes for a `Y_ERROR`: `P_INV`, `N1(f)`, `P` on one qudit.

    The flip between the two acts as P X P^-1, which is Y up to a phase.
    """
    ops = circuit.operations
    out = set()
    for i in range(1, len(ops) - 1):
        op = ops[i]
        if op.name == "N1" and (op.params or {}).get("noise_channel") == "f":
            q = op.qudit_index
            before, after = ops[i - 1], ops[i + 1]
            if before.name == "P_INV" and before.qudit_index == q and after.name == "P" and after.qudit_index == q:
                out.add(i)
    return out


def _readout_flips(circuit, ancilla: int) -> dict:
    """
    {instruction index: record} of the flips of noisy measurements in a circuit of `from_stim`.

    `from_stim` measures with a flip through its ancilla: it resets the ancilla, copies the measured
    Pauli onto it, puts the flip `N1(f, p)` on it and measures it. A flip on the ancilla whose next
    operation on the ancilla is that measurement flips the record of the measurement only.
    """
    out = {}
    records = 0
    pending = None
    for i, op in enumerate(circuit.operations):
        touches = ancilla in (op.qudit_index, op.target_index)
        if op.name == "N1" and op.qudit_index == ancilla and (op.params or {}).get("noise_channel") == "f":
            pending = i
            continue
        if op.name in ("M", "M_X"):
            if touches and op.name == "M" and pending is not None:
                out[pending] = records
            records += 1
        if touches:
            pending = None
    return out


def provenance_text(prov: dict) -> str:
    """xtim's `# provenance` comments for the lines of a file, `# provenance none:` last."""
    out = [f"# provenance line {i}: " + " | ".join(locs) for i, locs in sorted((k, v) for k, v in prov.items()
                                                                              if k is not None)]
    if prov.get(None):
        out.append("# provenance none: " + " | ".join(prov[None]))
    return "\n".join(out) + ("\n" if out else "")
