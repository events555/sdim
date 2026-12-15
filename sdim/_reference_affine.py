"""
The reference shot's outcomes as an affine function of its draws, for the cached frame samplers
(see Program._cached_frame_shots and _FrameCache).

A cached `sample_measurements` call from a state of Python's `random` other than the cached shot's
needs that call's reference outcomes, which the reference shot computes on the tableau (tens of
milliseconds on large codes).  They are a function of the shot's draws alone:

* The shot runs without noise, and its draws are `random.choice(range(q))`, one per random
  measurement (M, M_X or RESET), in circuit order.  Which measurements are random depends only on
  the tableau's X and Z parts, which no draw changes, so the random records and the number of
  draws are the same in every shot (the cache checks the number when it is made).
* A random measurement's outcome is its draw.  Over the prime field GF(q), every phase update of
  the tableau (gates, Paulis, the row products of a measurement) adds phases and constants that
  depend on the X and Z parts only, and a deterministic outcome is such a sum.  So the outcomes
  are o(r) = b + A r mod q for the vector r of draws, a fixed A and b, and A is the identity on
  the random records.  o(r) is then determined by its entries on the random records.

The noiseless frame sampler (the frame kernel with every noise gate off) draws o(r) - o(r0) for
uniform r: its records are the shifts from a reference shot o(r0), and it samples the noiseless
outcomes exactly.  So each frame shot's shift is A (r - r0) with r - r0 its entries on the random
records.  Gauss-Jordan elimination of enough shots on those entries gives every column of A, and
a shot whose entries there reduce to zero must reduce to zero on every record, which is checked.
Then o(r) = o(r0) + A (r - r0) mod q, exactly the outcomes the tableau would compute for draws r,
whatever the seed of the frame shots: A is unique.

`build` makes the model, or returns None where it does not apply (no record order, too large,
NUMBA_DISABLE_JIT); the caller also checks one prediction against the tableau before using it.
"""
from __future__ import annotations

import numpy as np

from ._jit import _kernel

# The frame shots' seed (any seed gives the same model) and the shots beyond the number of draws,
# which make a shift space short of every column unlikely (about q**-slack) and check the model.
_SEED = 0x243F6A8885A308D3
_SLACK_Q2 = 64
_SLACK = 16
_MAX_TRIES = 3
# Work and memory bounds: elimination steps (64 records per step at q = 2), and frame records.
_MAX_STEPS = 4 * 10 ** 8
_MAX_ENTRIES = 6 * 10 ** 7


@_kernel
def _pack_columns(records, out):
    """out[s] = the bits of column s of records (0/1 values), record i at bit i % 64 of word i // 64."""
    n, m = records.shape
    for s in range(m):
        for w in range(out.shape[1]):
            out[s, w] = 0
    for i in range(n):
        w = i >> 6
        bit = np.uint64(1) << np.uint64(i & 63)
        for s in range(m):
            if records[i, s] != 0:
                out[s, w] |= bit


@_kernel
def _transpose_words(rec, n, m, out):
    """out[s] = the bits of shot s of rec (record i's shots as bits of the words rec[i]), as _pack_columns."""
    for s in range(m):
        for w in range(out.shape[1]):
            out[s, w] = 0
    for i in range(n):
        w = i >> 6
        sh = np.uint64(i & 63)
        for s in range(m):
            out[s, w] |= ((rec[i, s >> 6] >> np.uint64(s & 63)) & np.uint64(1)) << sh


@_kernel
def _eliminate_bits(shots, rows):
    """
    Gauss-Jordan elimination over GF(2) of the packed shots on the records `rows`: on success,
    shots[j] is 1 on rows[j] and 0 on the other rows, for j < len(rows), and every other shot is 0.
    """
    m, nw = shots.shape
    k = rows.shape[0]
    for j in range(k):
        r = rows[j]
        w = r >> 6
        bit = np.uint64(1) << np.uint64(r & 63)
        p = -1
        for s in range(j, m):
            if shots[s, w] & bit:
                p = s
                break
        if p < 0:
            return False
        if p != j:
            for t in range(nw):
                v = shots[p, t]
                shots[p, t] = shots[j, t]
                shots[j, t] = v
        for s in range(m):
            if s != j and (shots[s, w] & bit):
                for t in range(nw):
                    shots[s, t] ^= shots[j, t]
    for s in range(k, m):
        for t in range(nw):
            if shots[s, t] != 0:
                return False
    return True


@_kernel
def _inverse_mod(a, q):
    t, nt, r, nr = 0, 1, q, a % q
    while nr != 0:
        c = r // nr
        t, nt = nt, t - c * nt
        r, nr = nr, r - c * nr
    return t % q


@_kernel
def _eliminate_mod(shots, rows, q):
    """_eliminate_bits over GF(q), q prime below 2**31, on shots of int64 entries in [0, q)."""
    m, n = shots.shape
    k = rows.shape[0]
    for j in range(k):
        r = rows[j]
        p = -1
        for s in range(j, m):
            if shots[s, r] != 0:
                p = s
                break
        if p < 0:
            return False
        if p != j:
            for t in range(n):
                v = shots[p, t]
                shots[p, t] = shots[j, t]
                shots[j, t] = v
        inv = _inverse_mod(shots[j, r], q)
        if inv != 1:
            for t in range(n):
                shots[j, t] = shots[j, t] * inv % q
        for s in range(m):
            c = shots[s, r]
            if s != j and c != 0:
                c = q - c
                for t in range(n):
                    shots[s, t] = (shots[s, t] + c * shots[j, t]) % q
    for s in range(k, m):
        for t in range(n):
            if shots[s, t] != 0:
                return False
    return True


@_kernel
def _apply_bits(columns, base, draws, out):
    """out[i] = bit i of base XOR the columns of the draws that are 1."""
    nw = base.shape[0]
    acc = base.copy()
    for j in range(draws.shape[0]):
        if draws[j] & 1:
            for t in range(nw):
                acc[t] ^= columns[j, t]
    for i in range(out.shape[0]):
        out[i] = np.int64((acc[i >> 6] >> np.uint64(i & 63)) & np.uint64(1))


@_kernel
def _apply_mod(columns, base, draws, q, out):
    """out = base + sum_j draws[j] columns[j] mod q."""
    n = out.shape[0]
    for i in range(n):
        out[i] = base[i]
    for j in range(draws.shape[0]):
        c = draws[j] % q
        if c != 0:
            for i in range(n):
                out[i] = (out[i] + c * columns[j, i]) % q


class AffineReference:
    """o(r) = base + A r mod q for the draws r of a reference shot (see the module docstring)."""

    def __init__(self, q: int, num_records: int, columns: np.ndarray, base: np.ndarray):
        self.q = q
        self.num_records = num_records
        self.columns = columns       # A by column: packed bits (k, words) at q = 2, else (k, n) int64
        self.base = base             # b: packed bits at q = 2, else int64

    def outcomes(self, draws) -> np.ndarray:
        """The reference outcomes mod q (int64) of the draws, one per random measurement in order."""
        r = np.asarray(draws, dtype=np.int64)
        out = np.empty(self.num_records, dtype=np.int64)
        if self.q == 2:
            _apply_bits(self.columns, self.base, r, out)
        else:
            _apply_mod(self.columns, self.base, r, np.int64(self.q), out)
        return out


def _noiseless_shifts(plan, noise, shots: int, seed: int) -> np.ndarray:
    """The records (num_records, shots) of `shots` frame shots of the plan with every noise gate off."""
    from .program import _frame_block_size, _frame_ops, _init_sampled_noise
    kinds, modes, log_q, cdf_offset, cdf_data, cdf_len, table_offset, table_size, table_cdf, table_exponents = (
        noise[:10])
    modes = np.zeros_like(modes)            # _NOISE_NEVER
    next_hit = np.zeros(modes.shape[0], dtype=np.int64)
    block = _frame_block_size(plan.n_qudits, bool(plan.zf.any() or plan.z_live0.any()))
    width = min(block, shots)
    x = np.zeros((plan.n_qudits, width), dtype=np.int64)
    z = np.zeros((plan.n_qudits, width), dtype=np.int64)
    rng = np.zeros(4, dtype=np.uint64)
    _init_sampled_noise(rng, np.uint64(seed), modes, log_q, shots, next_hit)
    records = np.empty((plan.num_records, shots), dtype=np.int32)
    _frame_ops(plan.op, plan.qa, plan.qb, plan.pa, plan.pb, plan.zf, 0, plan.op.shape[0], plan.dimension,
               x, z, plan.z_live0, block, records, 0, shots, shots,
               np.zeros((0, 0, 4), dtype=np.int64), kinds, modes, log_q, next_hit,
               cdf_offset, cdf_data, cdf_len, table_offset, table_size, table_cdf, table_exponents, rng, True)
    return records


def _noiseless_shifts_packed(plan, noise, shots: int, seed: int) -> np.ndarray | None:
    """
    _noiseless_shifts at q = 2 with the packed frame kernel (sdim.frame_packed), whose records
    are those of the int64 kernel, as shots (shots, ceil(num_records / 64)) of _pack_columns; or
    None without the extension.
    """
    from ._backend import _native
    if _native() is None or plan.dimension != 2:
        return None
    from . import frame_packed
    from .program import _FramePlan, _FrameStream, _frame_block_size, _init_sampled_noise
    stream = object.__new__(_FrameStream)
    stream.__dict__.update(zip(_FrameStream._NOISE, noise))
    stream.modes = np.zeros_like(stream.modes)           # _NOISE_NEVER
    stream.memo = {}
    run_plan = object.__new__(_FramePlan)
    run_plan.__dict__.update(plan.__dict__)
    run_plan.shots = int(shots)
    stream.plan = run_plan
    stream.position = 0
    stream.block = _frame_block_size(plan.n_qudits, bool(plan.zf.any() or plan.z_live0.any()))
    stream.rng = np.zeros(4, dtype=np.uint64)
    stream.next_hit = np.zeros(stream.modes.shape[0], dtype=np.int64)
    _init_sampled_noise(stream.rng, np.uint64(seed), stream.modes, stream.log_q, shots, stream.next_hit)
    rec_lo, _, _ = frame_packed.PackedFrameShots(stream, None).next(shots)
    n = int(plan.num_records)
    out = np.empty((shots, max((n + 63) >> 6, 1)), dtype=np.uint64)
    _transpose_words(rec_lo, n, shots, out)
    return out


def build(plan, noise, random_rows: np.ndarray, reference: np.ndarray) -> AffineReference | None:
    """
    The model of the reference outcomes of the plan's circuit, from the noise arrays of its
    _FrameStream (`noise`), its random records in order and one shot's outcomes `reference`, or
    None where it does not apply.
    """
    try:
        from numba import config
        if config.DISABLE_JIT:
            return None
    except ImportError:
        return None
    q = int(plan.dimension)
    n = int(plan.num_records)
    rows = np.ascontiguousarray(random_rows, dtype=np.int64)
    k = rows.shape[0]
    ref0 = np.ascontiguousarray(reference, dtype=np.int64) % q
    if ref0.shape[0] != n or q < 2:
        return None
    nw = max((n + 63) >> 6, 1)
    if k == 0:
        if q == 2:
            base = np.zeros((1, nw), dtype=np.uint64)
            _pack_columns(ref0.reshape(n, 1), base)
            return AffineReference(q, n, np.zeros((0, nw), dtype=np.uint64), base[0])
        return AffineReference(q, n, np.zeros((0, n), dtype=np.int64), ref0)
    slack = _SLACK_Q2 if q == 2 else _SLACK
    m = k + slack
    steps = k * m * (nw if q == 2 else n)
    if steps > _MAX_STEPS or n * m > _MAX_ENTRIES:
        return None
    r0 = ref0[rows]
    for attempt in range(_MAX_TRIES):
        shots = _noiseless_shifts_packed(plan, noise, m, _SEED + attempt) if q == 2 else None
        if shots is None:
            records = _noiseless_shifts(plan, noise, m, _SEED + attempt)
        if q == 2:
            if shots is None:
                shots = np.empty((m, nw), dtype=np.uint64)
                _pack_columns(records, shots)
                del records
            if not _eliminate_bits(shots, rows):
                continue
            columns = np.ascontiguousarray(shots[:k])
            # b = o(r0) - A r0 = o(r0) + A r0 over GF(2).
            packed_ref = np.empty((1, nw), dtype=np.uint64)
            _pack_columns(ref0.reshape(n, 1), packed_ref)
            correction = np.empty(n, dtype=np.int64)
            _apply_bits(columns, np.zeros(nw, dtype=np.uint64), r0, correction)
            base = np.empty((1, nw), dtype=np.uint64)
            _pack_columns((ref0 ^ correction).reshape(n, 1), base)
            return AffineReference(q, n, columns, base[0])
        shots = np.ascontiguousarray(records.T, dtype=np.int64)
        del records
        if not _eliminate_mod(shots, rows, np.int64(q)):
            continue
        columns = np.ascontiguousarray(shots[:k])
        correction = np.empty(n, dtype=np.int64)
        _apply_mod(columns, np.zeros(n, dtype=np.int64), r0, np.int64(q), correction)
        return AffineReference(q, n, columns, (ref0 - correction) % q)
    return None
