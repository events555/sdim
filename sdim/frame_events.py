"""
The frame sampler's detectors and observables at q = 2, drawn fault by fault instead of gate by gate.

`Program.sample_detectors` and `iter_detectors` run here at q = 2 when every detector and
observable is linear in the records, the program starts in a computational basis state, and the
analysis below proves that the frame's random fills do not reach any of them.  The values are
byte for byte those of the frame kernels (`_frame_ops` and `sdim.frame_packed`) under the same
seeds, which the tests check, so the route changes only the speed.  Here q is the qudit
dimension.

Why it holds.  At q = 2 the frame kernels are linear over GF(2): the records of a shot are a sum
of the effects of its inputs, which are the random fills (the initial Z rows, the Z row after an
M or RESET with a live Z, the X row after an M_X) and the noise events, and every detector or
observable is a constant plus a sum of records.  `_analyze` runs the transpose of the packed
kernel `_packed_apply2` backwards over the ops, one bit per detector and observable, mirroring its
Z-liveness skips: at every op it holds which columns each X and Z frame bit there reaches.  If no
fill (and no initial Z row) reaches any column, the columns of a shot are their constants plus the
effects of its noise events, which `_analyze` lists at every noise gate (one sparse column list per
X and Z part of each of its qudits).  Otherwise the program keeps the frame kernels.

Random numbers.  On the chain stream of `sdim.frame_chain` (SDIM_FRAME_CHAIN=1), each group of equal noise
mechanisms draws from its own generators, keyed by the stream's seed and the block, and no fill
draws from them, so this sampler walks only the groups with a mechanism that reaches a column
(`frame_chain.visible_groups`) and never draws a fill: sdim._native's ChainRunner (q = 2) and
ChainRunnerQ (q > 2), or `frame_chain.event_run` in numba at q = 2.  The rest of this paragraph,
and the jumps and runners below, are those of the default stream (also drawn for a shot count
beyond int64).  The events must be the frame kernels' own, so this sampler draws every number
they draw, in the same order: block by block of the stream's block size, and within a block in op
order, a noise gate drawing its errors on the shots of the block where it fires (geometric skips
over all the shots, as there).  A fill draws one xoshiro256** output per shot and, at q = 2, keeps
no state (Lemire's method rejects nothing for n = 2), so its outputs are skipped with a jump of
the generator: the state after n steps is c(T) s for c(x) = x**n mod P(x), P the characteristic
polynomial of the generator's linear step T (found by Berlekamp-Massey, see `_charpoly`, and kept
as `_P_LOW_WORDS`).
The fills between two noise gates form runs; each run of each block is one jump of 256 steps,
whatever its length, and a jump is applied only before the next draw or at the end of the block.

Cost.  Per shot: the noise events (their draws and one toggle per column of their effect), the
geometric gates that fire, found through a bucket per block instead of a scan of every gate, the
jumps of the runs (per block, not per shot), and filling the output rows with the constants.
Nothing depends on the number of gates that do not fire, the fills or the qudits, and the output is
written directly, unpacked or bit-packed.

With the C++ extension, `_Layout.native` builds `EventRunner` (native/src/frame_events.cpp), which
runs the loop of `_event_run` with the same draws in the same order (xoshiro256**, Lemire, the
skips of `sdim._geometric` without libm, the same jumps), so the bytes are those of the numba
kernel. The numba passes in `sdim._frame_event_kernel` load only on fallback, including for
float outputs.

At q > 2 (any q below 2**31), with the C++ extension only.  The frame kernels are linear over Z_q,
so the same argument holds with coefficients: `frame_events_analyze_q` runs the transpose of
`_frame_ops` backwards mod q, and `EventModelQ` keeps each noise component's (column, coefficient)
list; an event of exponent e adds e * coefficient mod q to each of its columns.  A fill now draws
Lemire's bounded integer on q, which can reject and draw again, so it cannot be jumped over:
`EventRunnerQ` (native/src/frame_events_q.cpp) steps the generator through every fill draw,
rejections included, in the frame kernels' order, and only discards the values.  The noise draws,
the geometric skips and their order are those of the frame kernels, so the bytes are theirs under
the same seeds (the tests check this at q = 3, 5, 7, 65537 and 2147483629).  Without the extension,
or for bit-packed outputs, the frame kernels run as before.
"""

from __future__ import annotations

import numpy as np

from . import _backend
from .program import _NOISE_ALWAYS, _NOISE_GEOMETRIC, _NOISE_PER_SHOT, _Z_A

# Ops of the packed frame kernel at q = 2 (see sdim.frame_packed._packed_apply2).
_CNOT, _CNOT_INV, _NOISE1, _NOISE2 = 9, 10, 17, 18
_M, _M_X, _RESET = 14, 15, 16
_H, _H_INV, _P, _P_INV, _CZ, _CZ_INV, _SWAP = 5, 6, 7, 8, 11, 12, 13

# Shots per call of the kernel, in blocks: bounds the bucket array of a call.
_PIECE_BLOCKS = 4096

_ONE = np.uint64(1)


# --------------------------------------------------------------------------
# Jumps of xoshiro256**


def _xoshiro_step(s):
    """The next state of xoshiro256** (Python ints)."""
    m = (1 << 64) - 1
    s0, s1, s2, s3 = s
    t = (s1 << 17) & m
    s2 ^= s0
    s3 ^= s1
    s1 ^= s2
    s0 ^= s3
    s2 ^= t
    s3 = ((s3 << 45) | (s3 >> 19)) & m
    return s0, s1, s2, s3


def _charpoly() -> int:
    """
    The characteristic polynomial of xoshiro256's linear step, as a Python int (bit i the
    coefficient of x**i, degree 256), by Berlekamp-Massey on 512 bits of one state bit.  The step
    has full period 2**256 - 1, so the polynomial is primitive and the minimal polynomial of
    any nonzero bit sequence of the state; the result is checked to have degree 256.
    """
    s = (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0x2545F4914F6CDD1D)
    bits = []
    for _ in range(512):
        bits.append(s[0] & 1)
        s = _xoshiro_step(s)
    # Berlekamp-Massey over GF(2); c and b are connection polynomials, bit i the coefficient of D**i.
    c, b, length, m = 1, 1, 0, 1
    for n, bit in enumerate(bits):
        d = bit
        for i in range(1, length + 1):
            d ^= ((c >> i) & 1) & bits[n - i]
        if d == 0:
            m += 1
        elif 2 * length <= n:
            t = c
            c ^= b << m
            length = n + 1 - length
            b = t
            m = 1
        else:
            c ^= b << m
            m += 1
    if length != 256:
        raise RuntimeError(f"xoshiro256's step has a minimal polynomial of degree {length}, not 256")
    # The connection polynomial is the reversed characteristic polynomial.
    return sum(((c >> i) & 1) << (256 - i) for i in range(257))


# The coefficients of x**0 .. x**255 of P, low word first: what _charpoly finds (a test checks
# them), kept here because finding them takes longer than a first call's jumps.
_P_LOW_WORDS = (0x9D116F2BB0F0F001, 0x0280002BCEFD1A5E, 0x04B4EDCF26259F85, 0x0003C03C3F3ECB19)
_P_LOW = np.array(_P_LOW_WORDS, dtype=np.uint64)


def _poly_low() -> np.ndarray:
    """The coefficients of x**0 .. x**255 of P, four uint64 words (P = x**256 + these)."""
    return _P_LOW


def jump_polys(steps: np.ndarray) -> np.ndarray:
    """(len(steps), 4) uint64: x**n mod P for each n of steps."""
    steps = np.ascontiguousarray(steps, dtype=np.int64)
    out = np.zeros((steps.shape[0], 4), dtype=np.uint64)
    native = _backend._native()
    if native is not None:
        native.jump_polys(steps, _poly_low(), out)
        return out
    from ._frame_event_kernel import _poly_powers
    scratch = np.zeros((3, 4), dtype=np.uint64)
    _poly_powers(steps, _poly_low(), out, scratch[0], scratch[1], scratch[2])
    return out


def _analyze(op, qa, qb, pa, zf, n_qudits, num_records, rec_off, rec_cols, num_gates, ncols_words,
             comp_start, comp_end, cols):
    native = _backend._native()
    if native is not None:
        return native.frame_events_analyze_bits(op, qa, qb, pa, zf, n_qudits, ncols_words, rec_off, rec_cols,
                                                comp_start, comp_end, cols)
    from ._frame_event_kernel import _analyze_numba
    sx = np.zeros((n_qudits, ncols_words), dtype=np.uint64)
    sz = np.zeros((n_qudits, ncols_words), dtype=np.uint64)
    ranges = np.zeros((4, n_qudits), dtype=np.int64)
    return _analyze_numba(op, qa, qb, pa, zf, np.int64(n_qudits), np.int64(num_records), rec_off,
                          rec_cols, np.int64(num_gates), sx, sz, ranges[0], ranges[1], ranges[2], ranges[3],
                          comp_start, comp_end, cols, np.zeros(num_records, dtype=np.bool_),
                          np.zeros(num_gates, dtype=np.bool_))


# The fields of a gate's record in _event_run, one 64-byte row per gate, so that a firing gate
# touches one cache line: its next hit (geometric gates), log(1 - p) (as float64 bits), kind |
# mode << 8 | (fill runs before it) << 16, and how to find its columns.  When it has at most
# _INLINE of them, they are the int32 fields 8 .. 15, padded with column 0, and the fourth field
# is negative, with the component of slot t (4 for padding) in its bits 3 t .. 3 t + 2: an event
# lists every slot and keeps those of its components, without a branch.  Otherwise the fourth field holds the ends of
# the column lists of the components in 16 bits each (relative to the first), and the fifth the
# start of the lists in comp_cols.
_G_NEXT, _G_LOGQ, _G_KIND, _G_ENDS, _G_START = range(5)
_INLINE = 8
_INLINE_FLAG = np.int64(-1 << 63)
_MAX_ENDS = 0x7FFF
_LOW32 = np.int64(0xFFFFFFFF)
# The column lists of _analyze first get 8 entries per noise gate and this many more; it runs again
# with 4 times the room when they do not fit.
_ANALYZE_ROOM = 4096


def __getattr__(name):
    if name not in (
        "_poly_mulmod", "_poly_powers", "_jump", "_trim", "_xor_row", "_clear_row", "_row_nonzero",
        "_swap_row", "_xor_cols", "_append_bits", "_ctz", "_analyze_numba", "_next", "_double", "_below",
        "_next_hit", "_draw_table", "_draw2", "_flip_out", "_fill_rows", "_write_rows", "_schedule",
        "_list_toggles", "_apply_sliced", "_apply_direct", "_apply_rows", "_flush", "_event_run", "_gate_columns",
    ):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import _frame_event_kernel
    value = getattr(_frame_event_kernel, name)
    globals()[name] = value
    return value


class EventModel:
    """
    What the event sampler needs of a plan and its detectors at q = 2: the noise gates' column
    lists, the fill runs of a block, and the constants of the columns (see the module docstring).
    `build` returns None where the sampler does not apply.
    """

    def __init__(self, comp_off, comp_cols, runs_before, run_rows, consts, n_det, n_obs):
        self.comp_off = comp_off
        self.comp_cols = comp_cols
        self.runs_before = runs_before
        self.run_rows = run_rows
        self.consts = consts
        self.n_det = n_det
        self.n_obs = n_obs
        self._polys = {}
        self._layout = None

    @staticmethod
    def build(plan, linear: dict, widths: tuple):
        """The model of a plan at q = 2 and its linear columns (linear[False] the detectors, linear[True]
        the observables, as in _DetectorProgram), or None if a fill reaches a column."""
        if plan.dimension != 2:
            return None
        op, zf = plan.op, plan.zf
        n_det, n_obs = int(widths[0]), int(widths[1])
        ncols = n_det + n_obs
        num_records = plan.num_records
        native = _backend._native()
        if native is not None:
            # What the code below makes of the forms, in C++ (None: build returns None; False: the
            # forms are not as it reads them, and the code below reads them).
            columns = native.event_model_columns(linear[False], linear[True], n_det, n_obs, int(num_records))
            if columns is None:
                return None
            if columns is not False:
                consts, rec_off, rec_cols = columns
                return EventModel._from_columns(plan, consts, rec_off, rec_cols, n_det, n_obs, native)
        consts = np.zeros(ncols, dtype=np.uint8)
        term_rows, term_cols = [], []
        for is_logical, base, width in ((False, 0, n_det), (True, n_det, n_obs)):
            form = linear[is_logical]
            if form is None:
                if width:
                    return None
                continue
            offsets, rows, coefs, cs, cols = form
            if not np.array_equal(cols, np.arange(width)):
                return None
            # The packed kernels XOR the records of a column and add its constant as 0 or 1.
            if np.any((coefs % 2) != 1) or np.any((cs != 0) & (cs != 1)):
                return None
            if np.any((rows < 0) | (rows >= num_records)):
                return None
            consts[base:base + width] = cs
            term_rows.append(rows)
            term_cols.append(base + np.repeat(np.arange(width, dtype=np.int64), np.diff(offsets)))
        # A record read twice by a column toggles it twice: a record's columns are those it is read
        # by an odd number of times, in increasing order.
        rows = np.concatenate(term_rows) if term_rows else np.zeros(0, dtype=np.int64)
        cols = np.concatenate(term_cols) if term_cols else np.zeros(0, dtype=np.int64)
        key = np.sort(rows * max(ncols, 1) + cols)
        if key.shape[0]:
            start = np.flatnonzero(np.concatenate([[True], key[1:] != key[:-1]]))
            odd = np.diff(np.append(start, key.shape[0])) % 2 == 1
            key = key[start[odd]]
        rec_rows = key // max(ncols, 1)
        rec_cols = key - rec_rows * max(ncols, 1)
        rec_off = np.zeros(num_records + 1, dtype=np.int64)
        np.cumsum(np.bincount(rec_rows, minlength=num_records), out=rec_off[1:])
        return EventModel._from_columns(plan, consts, rec_off, rec_cols, n_det, n_obs, native)

    @staticmethod
    def _from_columns(plan, consts, rec_off, rec_cols, n_det: int, n_obs: int, native):
        """The rest of `build`, from the columns of each record (rec_off, rec_cols) and the constants."""
        op, zf = plan.op, plan.zf
        ncols = n_det + n_obs
        num_records = plan.num_records
        noise_ops = plan.noise_ops
        num_gates = int(noise_ops.shape[0])
        if num_gates and not np.array_equal(plan.pa[noise_ops], np.arange(num_gates)):
            return None
        ncols_words = (ncols + 63) >> 6
        n_qudits = int(plan.n_qudits)
        cap = 8 * num_gates + _ANALYZE_ROOM
        while True:
            comp_start = np.zeros(4 * num_gates, dtype=np.int64)
            comp_end = np.zeros(4 * num_gates, dtype=np.int64)
            cols = np.empty(cap, dtype=np.int32)
            n = _analyze(op, plan.qa, plan.qb, plan.pa, zf, n_qudits, num_records, rec_off,
                         rec_cols, num_gates, ncols_words, comp_start, comp_end, cols)
            if n != -2:
                break
            cap *= 4
        if n < 0:
            return None
        if native is not None:
            # What the code below makes of the components and the plan, in C++ (False: its arguments
            # are not as it reads them, and the code below raises what it raises).
            layout = native.event_model_layout(comp_start, comp_end, cols, op, zf, plan.z_live0, num_gates,
                                               _MAX_ENDS, _Z_A, _M, _M_X, _RESET, _NOISE1, _NOISE2)
            if layout is None:
                return None
            if layout is not False:
                return EventModel(*layout, consts, n_det, n_obs)
        # The components were written backwards; lay them out in gate order.
        lengths = comp_end - comp_start
        comp_off = np.zeros(4 * num_gates + 1, dtype=np.int64)
        np.cumsum(lengths, out=comp_off[1:])
        comp_cols = cols[np.repeat(comp_start - comp_off[:-1], lengths) + np.arange(comp_off[-1], dtype=np.int64)]
        # A gate's record keeps its column counts in 16 bits.
        if num_gates and int((comp_off[4::4] - comp_off[:-1:4]).max()) > _MAX_ENDS:
            return None
        # The draw order of a block: the live initial Z rows, then the fills and noise gates of the
        # ops in op order (sdim.frame_packed.PackedFrameShots).
        fills = (op == _M_X) | (((op == _M) | (op == _RESET)) & ((zf & _Z_A) != 0))
        noise = (op == _NOISE1) | (op == _NOISE2)
        drawing = np.flatnonzero(fills | noise)
        is_fill = np.concatenate([np.ones(int(plan.z_live0.sum()), dtype=np.bool_), fills[drawing]])
        run_start = is_fill & np.concatenate([[True], ~is_fill[:-1]]) if is_fill.shape[0] else is_fill
        run_id = np.cumsum(run_start) - 1
        num_runs = int(run_start.sum())
        run_rows = np.bincount(run_id[is_fill], minlength=num_runs).astype(np.int64)
        runs_before = np.cumsum(run_start)[~is_fill].astype(np.int64)
        return EventModel(comp_off, comp_cols, runs_before, run_rows, consts, n_det, n_obs)

    def layout(self, stream, g: int) -> _Layout:
        """The `_Layout` of a stream on the model's ops: the last one where the block and noise match."""
        key = (stream.block, np.array(stream.modes[:g], dtype=np.int64), np.array(stream.kinds[:g], dtype=np.int64),
               np.array(stream.log_q[:g], dtype=np.float64), np.asarray(stream.cdf_offset).copy(),
               np.asarray(stream.cdf_data).copy())
        last = self._layout
        if last is not None and last.key[0] == key[0] and all(
                a.shape == b.shape and np.array_equal(a, b) for a, b in zip(last.key[1:], key[1:])):
            return last
        self._layout = _Layout(stream, self, g, key)
        return self._layout

    def polys(self, width: int) -> np.ndarray:
        """The jumps over the fill runs of a block of `width` shots."""
        out = self._polys.get(width)
        if out is None:
            out = jump_polys(self.run_rows * width)
            if len(self._polys) > 8:
                self._polys.clear()
            self._polys[width] = out
        return out



class _Layout:
    """
    The parts of an EventFrameShots that depend on the model, the block and the noise only (not on
    the call's generator), kept on the model across calls, with a pool of the kernel's scratch.
    """

    def __init__(self, stream, model, g: int, key: tuple):
        self.key = key
        modes = key[1]
        self.every = np.flatnonzero((modes == _NOISE_ALWAYS) | (modes == _NOISE_PER_SHOT)).astype(np.int64)
        gate = np.zeros((g, 8), dtype=np.int64)
        gate.view(np.float64)[:, _G_LOGQ] = stream.log_q[:g]
        gate[:, _G_KIND] = np.asarray(stream.kinds[:g], dtype=np.int64) | (modes << 8) | (model.runs_before << 16)
        off = model.comp_off.reshape(-1)
        # (Padding toggles column 0 by 0, so there must be a column.)
        inline = bool(model.n_det + model.n_obs > 0)
        native = _backend._native()
        if native is not None:
            native.frame_events_gate_columns(off, model.comp_cols, inline, gate)
        else:
            from ._frame_event_kernel import _gate_columns
            _gate_columns(off, model.comp_cols, inline, gate, gate.view(np.int32))
        # The ring's bitsets over the gates stay within about 1 MiB
        # (a power of 2, as is the block).
        ring_size = 2
        while ring_size < 256 and ring_size * 2 * max(g, 1) <= 1 << 23:
            ring_size *= 2
        self.lo_shape = (model.n_det + model.n_obs, (stream.block + 63) // 64)
        self.gate = gate
        self.flips = (model.consts[:model.n_det].astype(np.int64), model.consts[model.n_det:].astype(np.int64))
        # The expected toggles of a shot: a gate's event toggles about half of its columns.
        log_q = np.asarray(stream.log_q[:g], dtype=np.float64)
        fire = np.where(modes == _NOISE_GEOMETRIC, -np.expm1(log_q), 0.0)
        fire[modes == _NOISE_ALWAYS] = 1.0
        per_shot = np.flatnonzero(modes == _NOISE_PER_SHOT)
        if per_shot.shape[0]:
            fire[per_shot] = 1.0 - np.asarray(stream.cdf_data)[np.asarray(stream.cdf_offset)[per_shot]]
        sizes = off[4::4] - off[:-1:4] if g else np.zeros(0, dtype=np.int64)
        self.toggles = float((fire * sizes).sum()) / 2
        # The kernel's scratch.  The ring is all zero (and rlo, rhi at their bounds) between calls.
        nwg = (g + 63) >> 6
        cap = int(min(1 << 23, 4 * _MAX_ENDS + 4 * self.toggles * stream.block))
        self.scratch_shape = {
            "ring": ((ring_size, nwg), np.uint64, None),
            "rlo": (ring_size, np.int64, nwg),
            "rhi": (ring_size, np.int64, None),
            "far": (g, np.int64, None),
            "fire": (g, np.int64, None),
            "tog": (cap, np.int64, None),
            "order": (cap, np.int64, None),
            "order_start": (stream.block + 1, np.int64, None),
            "tile": (64, np.uint64, None),
            "tile_hi": (64, np.uint64, None),
        }
        self.rows = {}
        self.pool = []
        self._native = None
        self._stream_arrays = (stream.cdf_offset, stream.cdf_data, stream.cdf_len, stream.table_offset,
                               stream.table_size, stream.table_cdf, stream.table_exponents)
        self._model = model

    def native(self):
        """The C++ runner of sdim._native for this layout (`EventRunner`), or None without the extension."""
        if self._native is None:
            from ._backend import _native, native_isa
            module = _native()
            if module is None or not hasattr(module, "EventRunner"):
                self._native = False
            else:
                from . import _geometric as geo
                from .dem_fast import _INV_C, _LN2, _LN_C
                model = self._model
                cdf_offset, cdf_data, cdf_len, table_offset, table_size, table_cdf, table_exponents = (
                    self._stream_arrays)
                self._native = module.EventRunner(
                    self.gate, np.ascontiguousarray(model.comp_cols, dtype=np.int32), self.every,
                    np.ascontiguousarray(cdf_offset, dtype=np.int64), np.ascontiguousarray(cdf_data, dtype=np.float64),
                    int(cdf_len), np.ascontiguousarray(table_offset, dtype=np.int64),
                    np.ascontiguousarray(table_size, dtype=np.int64),
                    np.ascontiguousarray(table_cdf, dtype=np.float64),
                    np.ascontiguousarray(np.asarray(table_exponents, dtype=np.int64).reshape(-1, 4)),
                    model.polys(self.key[0]), model.consts, model.n_det, model.n_obs, self.key[0],
                    np.ascontiguousarray(_LN_C), np.ascontiguousarray(_INV_C), np.ascontiguousarray(geo._LN_C_LO),
                    np.ascontiguousarray(geo._INV_K_HI), np.ascontiguousarray(geo._INV_K_LO), float(_LN2),
                    float(geo._LN2_LO), native_isa())
        return self._native or None

    def take_scratch(self) -> tuple:
        """(scratch, lo) of the kernel, from the pool or new; give them back with `give_scratch`."""
        try:
            return self.pool.pop()
        except IndexError:
            scratch = {name: (np.zeros(shape, dtype=dtype) if fill is None else np.full(shape, fill, dtype=dtype))
                       for name, (shape, dtype, fill) in self.scratch_shape.items()}
            return scratch, np.zeros(self.lo_shape, dtype=np.uint64)

    def give_scratch(self, scratch: tuple):
        if len(self.pool) < 2:
            self.pool.append(scratch)


class EventFrameShots:
    """
    The detector and observable rows of the frame shots after the reference shot, from the event
    sampler: a shot source of `_ArraySampler`, whose `compute` writes the rows of the shots that
    `next` took.  It takes over the stream's generator and next hits.
    """

    def __init__(self, stream, model: EventModel):
        self.stream = stream
        self.model = model
        plan = stream.plan
        self.dimension = 2
        self.shots = plan.shots
        self.alignment = stream.block
        self.piece = stream.block * _PIECE_BLOCKS
        # A noise model may describe more gates than the circuit has; the others never draw.
        g = int(plan.noise_ops.shape[0])
        self.num_gates = g
        self._chain = getattr(stream, "chain", None)
        if self._chain is not None:
            self._chain_setup()
            return
        layout = model.layout(stream, g)
        self.every, self.flips, self.toggles, self._rows = layout.every, layout.flips, layout.toggles, layout.rows
        self._layout = layout
        self._full = model.polys(stream.block)
        self.gate = layout.gate.copy()
        self.gate[:, _G_NEXT] = stream.next_hit[:g]

    @property
    def position(self) -> int:
        return self.stream.position

    def next(self, count: int) -> tuple:
        """Takes the next `count` shots: (first, last) for `compute`, which must run next."""
        stream = self.stream
        first = stream.position
        last = first + count
        if not first <= last <= self.shots or (last != self.shots and last % stream.block):
            raise ValueError(f"Cannot run the frame from shot {first} to shot {last} of {self.shots} "
                             f"in blocks of {stream.block}.")
        stream.position = last
        return first, last

    @staticmethod
    def _no_row(out):
        return np.zeros(0, dtype=out.dtype)

    @staticmethod
    def _target(out, bit_packed: bool) -> tuple:
        """(out, its uint64 view, mode) for _write_rows, as sdim.frame_packed.write picks them."""
        if bit_packed:
            return out, _NO_WORDS, 0
        if out.dtype == np.uint8 and out.shape[1] % 8 == 0 and out.flags.c_contiguous:
            return out, out.view(np.uint64), 1
        return out, _NO_WORDS, 2

    def _direct(self, outs, bit_packed: bool):
        """(det_row, obs_row) for _event_run's `direct` on outs, or None where the bit-sliced
        scratch costs less (or the dtype has no XOR)."""
        n_cols = self.model.n_det + self.model.n_obs
        if _DIRECT_TOGGLES * self.toggles > n_cols:
            return None
        if not bit_packed and not all(np.issubdtype(o.dtype, np.integer) for o in outs):
            return None
        key = (bit_packed,) + tuple(o.dtype for o in outs)
        rows = self._rows.get(key)
        if rows is None:
            rows = []
            for flip, out in zip(self.flips, outs):
                if bit_packed:
                    rows.append(np.packbits(flip.astype(np.uint8), bitorder="little"))
                else:
                    rows.append(flip.astype(out.dtype))
            rows = self._rows[key] = tuple(rows)
        return rows

    def _chain_setup(self):
        """The chain stream's groups, which of them reach a column, and sdim._native's ChainRunner
        for them (kept on the model while the block and the groups stay)."""
        chain = self._chain
        stream, model = self.stream, self.model
        groups = chain.groups_of(stream)
        from ._backend import _native, native_isa
        module = _native()
        isa = native_isa() if module is not None else None
        cached = getattr(model, "_chain_runner", None)
        if cached is not None and cached[0] == (stream.block, isa) and cached[1] is groups:
            self._groups, self._visible, self._runner = cached[1:]
            return
        visible = chain.visible_groups(groups, model.comp_off)
        runner = None
        if module is not None and hasattr(module, "ChainRunner"):
            from . import _geometric as geo
            from .dem_fast import _INV_C, _LN2, _LN_C
            table_exponents = np.ascontiguousarray(np.asarray(stream.table_exponents, dtype=np.int64).reshape(-1, 4))
            runner = module.ChainRunner(
                *groups.arrays, np.ascontiguousarray(stream.table_cdf, dtype=np.float64), table_exponents,
                np.ascontiguousarray(stream.cdf_data, dtype=np.float64), int(stream.cdf_len),
                np.ascontiguousarray(model.comp_off, dtype=np.int64), np.ascontiguousarray(model.comp_cols, dtype=np.int32),
                np.ascontiguousarray(model.consts, dtype=np.uint8), int(model.n_det), int(model.n_obs), int(stream.block),
                np.ascontiguousarray(_LN_C), np.ascontiguousarray(_INV_C), np.ascontiguousarray(geo._LN_C_LO),
                np.ascontiguousarray(geo._INV_K_HI), np.ascontiguousarray(geo._INV_K_LO), float(_LN2),
                float(geo._LN2_LO), isa)
        model._chain_runner = ((stream.block, isa), groups, visible, runner)
        self._groups, self._visible, self._runner = groups, visible, runner

    def _chain_compute(self, first: int, last: int, outs: tuple, bit_packed: bool):
        stream, model = self.stream, self.model
        if self._runner is not None and all(o.dtype.kind in "biu" for o in outs):
            self._runner.run(first, last, self.shots, int(stream.seed), outs[0], outs[1], bit_packed)
            return
        groups = self._groups
        width = min(stream.block, self.shots)
        cap = int(groups.expected_events(width) * 1.25) + 64
        consts = np.asarray(model.consts, dtype=np.uint8)
        flips, views = [], []
        for flip, out in zip((consts[:model.n_det], consts[model.n_det:]), outs):
            flips.append(np.packbits(flip, bitorder="little"))
            if (not bit_packed and out.dtype == np.uint8 and out.shape[1] % 8 == 0 and out.flags.c_contiguous
                    and out.shape[0]):
                views.append(out.view(np.uint64))
            else:
                views.append(_NO_WORDS)
        self._chain.event_run(np.int64(first), np.int64(last), np.int64(stream.block), np.int64(self.shots),
                              np.uint64(stream.seed), *groups.arrays, stream.table_cdf, stream.table_exponents,
                              stream.cdf_data, np.int64(stream.cdf_len), self._visible, model.comp_off,
                              model.comp_cols, np.int64(model.n_det), np.int64(model.n_obs), flips[0], flips[1],
                              outs[0], views[0], outs[1], views[1], bit_packed, self._chain._SPREAD, np.int64(cap))

    def compute(self, span: tuple, outs: tuple, bit_packed: bool, warm: bool = False):
        """Writes the rows of the shots of span into outs (detectors, observables)."""
        first, last = span
        if last == first:
            return
        if self._chain is not None:
            self._chain_compute(first, last, outs, bit_packed)
            return
        stream = self.stream
        model = self.model
        block = stream.block
        width = (last - first) % block
        polys_last = model.polys(width) if width else self._full
        g = self.num_gates
        runner = self._layout.native()
        if runner is not None and all(o.dtype.kind in "biu" for o in outs):
            next_hit = stream.next_hit[:g]
            runner.run(first, last, self.shots, stream.rng, next_hit, polys_last, outs[0], outs[1], bit_packed, warm)
            self.gate[:, _G_NEXT] = next_hit
            return
        det_out, det64, det_mode = self._target(outs[0], bit_packed)
        obs_out, obs64, obs_mode = self._target(outs[1], bit_packed)
        rows = self._direct(outs, bit_packed)
        direct = rows is not None
        if not direct:
            rows = (self._no_row(outs[0]), self._no_row(outs[1]))
        from ._frame_event_kernel import _event_run
        sc, lo = self._layout.take_scratch()
        _event_run(np.int64(first), np.int64(last), np.int64(block), np.int64(self.shots), stream.rng, self.gate,
                   self.gate.view(np.float64), self.gate.view(np.int32), self.every, model.comp_cols,
                   stream.cdf_offset, stream.cdf_data, np.int64(stream.cdf_len), stream.table_offset,
                   stream.table_size, stream.table_cdf, stream.table_exponents, self._full, polys_last, sc["ring"],
                   sc["rlo"], sc["rhi"], sc["far"], sc["fire"], sc["tog"], sc["order"], sc["order_start"],
                   sc["tile"], sc["tile_hi"], lo, np.int64(model.n_det), self.flips[0], det_out, det64,
                   np.int64(det_mode), self.flips[1], obs_out, obs64, np.int64(obs_mode), direct, rows[0], rows[1])
        # (Only a run that finished leaves the scratch as the next run needs it.)
        self._layout.give_scratch((sc, lo))
        stream.next_hit[:g] = self.gate[:, _G_NEXT]


_NO_WORDS = np.zeros((0, 1), dtype=np.uint64)


# The analysis costs about one pass over the ops per 64 columns, and a shot of the frame kernels
# about one op per op: below this many shots per 64 columns it does not pay on a first call.
_MIN_SHOTS_PER_WORD = 4
_MAX_SCRATCH = 1 << 26
# _event_run writes the toggles into the rows (`direct`) while a shot has fewer than one per this
# many columns: a toggle there costs about as much as this many columns of the bit-sliced pass.
_DIRECT_TOGGLES = 4


# --------------------------------------------------------------------------
# q > 2: the same sampler with mod-q column lists, in C++ only (EventRunnerQ)

# The lane jumps of EventRunnerQ's fill windows: x**(i * 256 * 2**s) mod P for s in 0 .. 3 and
# i in 1 .. 15, in that order (see QWindow in native/src/frame_events_q.cpp).
_LANE_POLYS = None


def _lane_polys() -> np.ndarray:
    global _LANE_POLYS
    if _LANE_POLYS is None:
        _LANE_POLYS = jump_polys(np.array([i * (256 << s) for s in range(4) for i in range(1, 16)], dtype=np.int64))
    return _LANE_POLYS


class EventModelQ:
    """
    What the event sampler needs of a plan and its detectors at q > 2: each noise gate's four
    components as lists of (column, coefficient mod q), the fill rows of a block before each noise
    gate and in all, and the constants of the columns.  `build` returns None where the sampler does
    not apply.
    """

    def __init__(self, comp_off, comp_cols, comp_coefs, fills_before, total_fills, consts, n_det, n_obs, q):
        self.comp_off = comp_off
        self.comp_cols = comp_cols
        self.comp_coefs = comp_coefs
        self.fills_before = fills_before
        self.total_fills = total_fills
        self.consts = consts
        self.n_det = n_det
        self.n_obs = n_obs
        self.dimension = q
        self._runner = None

    @staticmethod
    def build(plan, linear: dict, widths: tuple, module):
        """The model of a plan at q > 2 and its linear columns (as EventModel.build), or None if a fill
        reaches a column; module is sdim._native, which runs the analysis."""
        q = int(plan.dimension)
        if not 3 <= q < 1 << 31:
            return None
        op, zf = plan.op, plan.zf
        n_det, n_obs = int(widths[0]), int(widths[1])
        ncols = n_det + n_obs
        num_records = plan.num_records
        consts = np.zeros(ncols, dtype=np.int64)
        term_rows, term_cols, term_coefs = [], [], []
        for is_logical, base, width in ((False, 0, n_det), (True, n_det, n_obs)):
            form = linear[is_logical]
            if form is None:
                if width:
                    return None
                continue
            offsets, rows, coefs, cs, cols = form
            if not np.array_equal(cols, np.arange(width)):
                return None
            # _linear_targets keeps values in [0, q) only from constants and coefficients there.
            if np.any((cs < 0) | (cs >= q)) or np.any((coefs < 0) | (coefs >= q)):
                return None
            if np.any((rows < 0) | (rows >= num_records)):
                return None
            consts[base:base + width] = cs
            term_rows.append(rows)
            term_cols.append(base + np.repeat(np.arange(width, dtype=np.int64), np.diff(offsets)))
            term_coefs.append(coefs)
        rows = np.concatenate(term_rows) if term_rows else np.zeros(0, dtype=np.int64)
        cols = np.concatenate(term_cols) if term_cols else np.zeros(0, dtype=np.int64)
        coefs = np.concatenate(term_coefs) if term_coefs else np.zeros(0, dtype=np.int64)
        # A record read twice by a column adds its coefficients (mod q).
        key = rows * max(ncols, 1) + cols
        order = np.argsort(key, kind="stable")
        key, coefs = key[order], coefs[order]
        start = np.flatnonzero(np.concatenate([[True], key[1:] != key[:-1]])) if key.shape[0] else key
        merged = np.add.reduceat(coefs % q, start) % q if key.shape[0] else coefs
        key = key[start]
        keep = merged != 0
        key, merged = key[keep], merged[keep]
        rec_rows = key // max(ncols, 1)
        rec_cols = key - rec_rows * max(ncols, 1)
        rec_off = np.zeros(num_records + 1, dtype=np.int64)
        np.cumsum(np.bincount(rec_rows, minlength=num_records), out=rec_off[1:])
        noise_ops = plan.noise_ops
        num_gates = int(noise_ops.shape[0])
        if num_gates and not np.array_equal(plan.pa[noise_ops], np.arange(num_gates)):
            return None
        i64 = lambda a: np.ascontiguousarray(a, dtype=np.int64)  # noqa: E731
        # The analysis gives up past about this many list entries touched.
        budget = 64 * (int(op.shape[0]) + ncols) + (1 << 24)
        result = module.frame_events_analyze_q(i64(op), i64(plan.qa), i64(plan.qb), i64(plan.pa), i64(plan.pb),
                                               i64(zf), int(plan.n_qudits), rec_off, i64(rec_cols), i64(merged),
                                               ncols, num_gates, q, budget)
        if result is None:
            return None
        comp_off, comp_cols, comp_coefs = result
        # The fills of a block: the live initial Z rows, then those of the ops before each noise gate.
        fills = (op == _M_X) | (((op == _M) | (op == _RESET)) & ((zf & _Z_A) != 0))
        n_live0 = int(plan.z_live0.sum())
        before = np.cumsum(fills) - fills
        fills_before = (n_live0 + before[noise_ops]).astype(np.int64)
        total_fills = n_live0 + int(fills.sum())
        return EventModelQ(comp_off, comp_cols, comp_coefs, fills_before, total_fills, consts, n_det, n_obs, q)

    def chain_runner(self, stream, chain, module):
        """sdim._native's ChainRunnerQ of the model for a stream's chain groups, kept while the block and
        the groups stay, or None without it."""
        groups = chain.groups_of(stream)
        from ._backend import native_isa
        isa = native_isa()
        cached = getattr(self, "_chain_runner", None)
        if cached is not None and cached[0] == (stream.block, isa) and cached[1] is groups:
            return cached[2]
        runner = None
        if hasattr(module, "ChainRunnerQ"):
            from . import _geometric as geo
            from .dem_fast import _INV_C, _LN2, _LN_C
            try:
                runner = module.ChainRunnerQ(
                    *groups.arrays, np.ascontiguousarray(stream.table_cdf, dtype=np.float64),
                    np.ascontiguousarray(np.asarray(stream.table_exponents, dtype=np.int64).reshape(-1, 4)),
                    np.ascontiguousarray(stream.cdf_data, dtype=np.float64), min(int(stream.cdf_len), 1 << 62),
                    np.ascontiguousarray(self.comp_off, dtype=np.int64),
                    np.ascontiguousarray(self.comp_cols, dtype=np.int32),
                    np.ascontiguousarray(self.comp_coefs, dtype=np.int64), self.consts, self.n_det, self.n_obs,
                    int(stream.block), self.dimension, np.ascontiguousarray(_LN_C), np.ascontiguousarray(_INV_C),
                    np.ascontiguousarray(geo._LN_C_LO), np.ascontiguousarray(geo._INV_K_HI),
                    np.ascontiguousarray(geo._INV_K_LO), float(_LN2), float(geo._LN2_LO), isa)
            except ValueError:
                runner = None
        self._chain_runner = ((stream.block, isa), groups, runner)
        return runner

    def runner(self, stream, g: int, module):
        """The EventRunnerQ of the model for a stream, kept for later streams with the same block and
        noise, or None where it rejects the noise (a distribution it cannot read)."""
        key = (stream.block, int(stream.cdf_len)) + tuple(
            np.asarray(a).copy() for a in (stream.modes[:g], stream.kinds[:g], stream.log_q[:g], stream.cdf_offset,
                                           stream.cdf_data, stream.table_offset, stream.table_size, stream.table_cdf,
                                           stream.table_exponents))
        last = self._runner
        if last is not None and last[0][:2] == key[:2] and all(
                a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
                for a, b in zip(last[0][2:], key[2:])):
            return last[1]
        from . import _geometric as geo
        from ._backend import native_isa
        from .dem_fast import _INV_C, _LN2, _LN_C
        # Outside the try below: an unsupported SDIM_NATIVE_ISA raises, the runner's ValueError does not.
        isa = native_isa()
        modes = np.ascontiguousarray(stream.modes[:g], dtype=np.int64)
        every = np.flatnonzero((modes == _NOISE_ALWAYS) | (modes == _NOISE_PER_SHOT)).astype(np.int64)
        # Above 2**62 the distribution cannot exist, and EventRunnerQ rejects a gate that reads one.
        cdf_len = min(int(stream.cdf_len), 1 << 62)
        try:
            runner = module.EventRunnerQ(
                np.ascontiguousarray(stream.log_q[:g], dtype=np.float64),
                np.ascontiguousarray(stream.kinds[:g], dtype=np.int64), modes, self.fills_before,
                int(self.total_fills), np.ascontiguousarray(self.comp_off, dtype=np.int64),
                np.ascontiguousarray(self.comp_cols, dtype=np.int32),
                np.ascontiguousarray(self.comp_coefs, dtype=np.int64), every,
                np.ascontiguousarray(stream.cdf_offset, dtype=np.int64),
                np.ascontiguousarray(stream.cdf_data, dtype=np.float64), cdf_len,
                np.ascontiguousarray(stream.table_offset, dtype=np.int64),
                np.ascontiguousarray(stream.table_size, dtype=np.int64),
                np.ascontiguousarray(stream.table_cdf, dtype=np.float64),
                np.ascontiguousarray(np.asarray(stream.table_exponents, dtype=np.int64).reshape(-1, 4)),
                _lane_polys(), self.consts, self.n_det, self.n_obs, int(stream.block), self.dimension,
                np.ascontiguousarray(_LN_C), np.ascontiguousarray(_INV_C), np.ascontiguousarray(geo._LN_C_LO),
                np.ascontiguousarray(geo._INV_K_HI), np.ascontiguousarray(geo._INV_K_LO), float(_LN2),
                float(geo._LN2_LO), isa)
        except ValueError:
            runner = None
        self._runner = (key, runner)
        return runner


class EventFrameShotsQ:
    """
    The detector and observable rows of the frame shots after the reference shot at q > 2, from
    EventRunnerQ or ChainRunnerQ. Only EventRunnerQ takes over the generator and next hits.
    """

    def __init__(self, stream, model: EventModelQ, runner):
        self.stream = stream
        self.model = model
        self.runner = runner
        self.dimension = model.dimension
        self.shots = stream.plan.shots
        self.alignment = stream.block
        self.piece = stream.block * _PIECE_BLOCKS
        self.num_gates = int(stream.plan.noise_ops.shape[0])

    @property
    def position(self) -> int:
        return self.stream.position

    next = EventFrameShots.next

    def compute(self, span: tuple, outs: tuple):
        """Writes the rows of the shots of span into outs (detectors, observables)."""
        first, last = span
        if last == first:
            return
        stream = self.stream
        # An iterator can be consumed in a different backend context than the one that built it.
        if stream.chain is not None:
            self.runner.run(first, last, self.shots, int(stream.seed), outs[0], outs[1])
            return
        next_hit = stream.next_hit[:self.num_gates]
        self.runner.run(first, last, self.shots, stream.rng, next_hit, outs[0], outs[1])


# Below this many shots per 64 columns a first call at q > 2 keeps the frame kernels (the analysis
# costs about a pass over the ops per column list it carries).
_MIN_SHOTS_PER_WORD_Q = 1


def event_frame(stream, program, widths, bit_packed: bool):
    """
    The event source of a q = 2 frame stream and the compute function of `_ArraySampler` on it, for
    the linear detectors and observables of program (a `_DetectorProgram`), or None where the
    sampler does not apply.  The model is kept on program for later calls on the same ops.
    """
    plan = stream.plan
    if plan.dimension > 2:
        return _event_frame_q(stream, program, widths, bit_packed)
    if plan.dimension != 2 or not plan.shots:
        return None
    # The block's scratch holds a word per 64 shots per column.
    if sum(widths) * ((stream.block + 63) // 64) * 8 > _MAX_SCRATCH:
        return None
    # A cached call's plan is a copy with its own shot count, sharing the arrays of the ops.
    cached = getattr(program, "_event_model", None)
    if cached is not None and cached[0] is plan.op:
        model = cached[1]
    else:
        threshold = _MIN_SHOTS_PER_WORD * ((sum(widths) + 63) // 64)
        if plan.shots < threshold:
            if getattr(stream, "chain", None) is None or _backend._native() is None:
                return None
            # Repeated small batches also amortize the analysis. Count only the
            # shots requested on this exact plan, never reuse a different plan's model.
            op, previous = getattr(program, "_event_deferred", (None, 0))
            total = plan.shots + (previous if op is plan.op else 0)
            if total < threshold:
                program._event_deferred = (plan.op, total)
                return None
        model = EventModel.build(plan, program.linear, widths)
        program._event_model = (plan.op, model)
    if model is None:
        return None
    source = EventFrameShots(stream, model)

    def compute(span, outs, warm=False):
        source.compute(span, outs, bit_packed, warm)

    return source, compute


def _event_frame_q(stream, program, widths, bit_packed: bool):
    """event_frame at q > 2, with the C++ extension only."""
    plan = stream.plan
    if bit_packed or not plan.shots:
        return None
    chain = getattr(stream, "chain", None)
    from ._backend import _native
    module = _native()
    if module is None or not hasattr(module, "EventRunnerQ"):
        return None
    cached = getattr(program, "_event_model", None)
    if cached is not None and cached[0] is plan.op:
        model = cached[1]
    else:
        if plan.shots < _MIN_SHOTS_PER_WORD_Q * ((sum(widths) + 63) // 64):
            return None
        model = EventModelQ.build(plan, program.linear, widths, module)
        program._event_model = (plan.op, model)
    if not isinstance(model, EventModelQ):
        return None
    if chain is not None:
        runner = model.chain_runner(stream, chain, module)
        if runner is None:
            return None
        source = EventFrameShotsQ(stream, model, runner)
        return source, source.compute
    g = int(plan.noise_ops.shape[0])
    runner = model.runner(stream, g, module)
    if runner is None:
        return None
    source = EventFrameShotsQ(stream, model, runner)
    return source, source.compute
