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

At q = 2 the shots stay packed by record (bit s of a record's words is shot s), as the packed frame
kernel writes them, with no transpose.  The elimination runs on the shots' small matrix of entries on
the random records, augmented with the identity: the pivot rows give, for each draw j, a combination
c_j of shots whose entries there are the unit draw e_j, so column j of A is the sum of those shots'
records; the other rows give combinations whose entries there are zero, so the same sum of records
must be zero on every record (the check above).  One product of the records (bits) with the
combinations (Four Russians, 8 shots per table) gives every column and every check at once; a record
whose bits equal an earlier record's (a stabilizer measured again) takes that record's row.

`build` makes the model, or returns None where it does not apply (no record order, too large,
NUMBA_DISABLE_JIT); the caller also checks one prediction against the tableau before using it.
"""
from __future__ import annotations

import numpy as np

from ._lazy_jit import _kernel, jit_enabled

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
def _solve_bits(rec, rows, m, mw, aug, out):
    """
    From the noiseless shots of rec (record i's shot s at bit s % 64 of rec[i, s // 64]), the
    matrix M (mw * 64, mw words) by shot of _model_bits: column j < k of M is the combination c_j
    of shots whose entries on the records rows sum to the unit vector e_j, column k + t a
    combination whose entries there sum to zero (and so must be zero on every record), for
    k = len(rows); False where the shots' entries on the rows do not span GF(2)**k.  aug is
    zeros (m, ceil(k / 64) + mw), the scratch of the elimination (no array is made here, so that
    loading the cached kernel does not import numba's array support).
    """
    k = rows.shape[0]
    kw = (k + 63) >> 6
    width = kw + mw
    # Row s: the entries of shot s on the rows (kw words), then the unit vector of s (mw words).
    for j in range(k):
        r = rows[j]
        bit = np.uint64(1) << np.uint64(j & 63)
        for s in range(m):
            if (rec[r, s >> 6] >> np.uint64(s & 63)) & np.uint64(1):
                aug[s, j >> 6] |= bit
    for s in range(m):
        aug[s, kw + (s >> 6)] = np.uint64(1) << np.uint64(s & 63)
    for j in range(k):
        w = j >> 6
        bit = np.uint64(1) << np.uint64(j & 63)
        p = -1
        for s in range(j, m):
            if aug[s, w] & bit:
                p = s
                break
        if p < 0:
            return False
        if p != j:
            for t in range(width):
                v = aug[p, t]
                aug[p, t] = aug[j, t]
                aug[j, t] = v
        for s in range(m):
            if s != j and (aug[s, w] & bit):
                for t in range(w, width):
                    aug[s, t] ^= aug[j, t]
    # Rows j < k are (e_j, c_j), rows k.. (0, a combination of zero sum): M is their second half by column.
    for s in range(out.shape[0]):
        for t in range(mw):
            out[s, t] = 0
    for c in range(m):
        cbit = np.uint64(1) << np.uint64(c & 63)
        cw = c >> 6
        for t in range(mw):
            v = aug[c, kw + t]
            while v:
                low = v & (~v + np.uint64(1))
                s = (t << 6) + _bit_index(low)
                out[s, cw] |= cbit
                v ^= low
    return True


@_kernel
def _bit_index(low):
    """The index of the one set bit of `low`."""
    i = 0
    if low & np.uint64(0xFFFFFFFF00000000):
        i += 32
    if low & np.uint64(0xFFFF0000FFFF0000):
        i += 16
    if low & np.uint64(0xFF00FF00FF00FF00):
        i += 8
    if low & np.uint64(0xF0F0F0F0F0F0F0F0):
        i += 4
    if low & np.uint64(0xCCCCCCCCCCCCCCCC):
        i += 2
    if low & np.uint64(0xAAAAAAAAAAAAAAAA):
        i += 1
    return i


@_kernel
def _model_bits(rec, n, mw, matrix, k, tables, acc, slots, out):
    """
    out[i] = the first k bits of record i's row of rec times `matrix` (_solve_bits) over GF(2), by
    eight shots at a time from tables of their 256 combinations; False if any of its other bits
    (the shots' combinations of zero sum on the random records) is not zero.  tables, zeros
    (mw * 8, 256, mw), and acc (mw) are scratch (see _solve_bits).

    A record whose mw words equal an earlier record's (a stabilizer measured again: its shift is
    the same in every noiseless shot) takes that record's row of out, which the same product
    gives, and whose check that record passed.  slots, a power of two of -1 (int64, at least
    2 n), is the scratch of the hash table of those records.
    """
    ow = matrix.shape[1]
    kw = out.shape[1]
    groups = mw * 8
    for g in range(groups):
        for b in range(8):
            row = g * 8 + b
            step = 1 << b
            for c in range(step, 2 * step):
                for t in range(ow):
                    tables[g, c, t] = tables[g, c - step, t] ^ matrix[row, t]
    last = np.uint64(0) if (k & 63) == 0 else ~((np.uint64(1) << np.uint64(k & 63)) - np.uint64(1))
    mask = slots.shape[0] - 1
    for i in range(n):
        h = np.uint64(0)
        for w in range(mw):
            h = (h ^ rec[i, w]) * np.uint64(0x9E3779B97F4A7C15)
        if h == 0:
            nonzero = False
            for w in range(mw):
                if rec[i, w]:
                    nonzero = True
            if not nonzero:
                for t in range(kw):
                    out[i, t] = 0
                continue
        pos = np.int64((h ^ (h >> np.uint64(29))) & np.uint64(mask))
        while True:
            j = slots[pos]
            if j < 0:
                break
            same = True
            for w in range(mw):
                if rec[j, w] != rec[i, w]:
                    same = False
                    break
            if same:
                break
            pos = (pos + 1) & mask
        if j >= 0:
            for t in range(kw):
                out[i, t] = out[j, t]
            continue
        slots[pos] = i
        for t in range(ow):
            acc[t] = 0
        for w in range(mw):
            v = rec[i, w]
            if v:
                for b in range(8):
                    byte = (v >> np.uint64(8 * b)) & np.uint64(0xFF)
                    if byte:
                        g = w * 8 + b
                        for t in range(ow):
                            acc[t] ^= tables[g, byte, t]
        for t in range(kw):
            out[i, t] = acc[t]
        if acc[kw - 1] & last:
            return False
        for t in range(kw, ow):
            if acc[t]:
                return False
    return True


@_kernel
def _apply_rows(rows, base, draws, packed, out):
    """
    out[i] = base[i] + (row i of A) . draws mod 2, A by record (_model_bits); packed is zeros
    (A's words per row), scratch (see _solve_bits).
    """
    kw = rows.shape[1]
    for j in range(draws.shape[0]):
        if draws[j] & 1:
            packed[j >> 6] |= np.uint64(1) << np.uint64(j & 63)
    for i in range(out.shape[0]):
        acc = np.uint64(0)
        for t in range(kw):
            acc ^= rows[i, t] & packed[t]
        acc ^= acc >> np.uint64(32)
        acc ^= acc >> np.uint64(16)
        acc ^= acc >> np.uint64(8)
        acc ^= acc >> np.uint64(4)
        acc ^= acc >> np.uint64(2)
        acc ^= acc >> np.uint64(1)
        out[i] = (base[i] + np.int64(acc & np.uint64(1))) & 1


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
    """
    Gauss-Jordan elimination over GF(q), q prime below 2**31, on shots (m, n) of int64 entries in [0, q):
    for each of the k random rows in turn a pivot shot is moved to row j, scaled to 1 at that row and
    cleared from every other shot. Afterwards shots[j] is the shift of the unit draw e_j for j < k, and
    shots[k:] must be zero (else the shifts are not linear in the draws and False is returned); False
    also if a random row has no pivot.
    """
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
        self.columns = columns       # A: by record at q = 2, (n, words) of draw bits, else by column (k, n) int64
        self.base = base             # b: int64

    def outcomes(self, draws) -> np.ndarray:
        """The reference outcomes mod q (int64) of the draws, one per random measurement in order."""
        r = np.asarray(draws, dtype=np.int64)
        out = np.empty(self.num_records, dtype=np.int64)
        if self.q == 2:
            _apply_rows(self.columns, self.base, r, np.zeros(self.columns.shape[1], dtype=np.uint64), out)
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


def _noiseless_shifts_packed(plan, noise, shots: int, seed: int) -> np.ndarray:
    """
    _noiseless_shifts at q = 2 with the packed frame kernel (sdim.frame_packed), whose records
    are those of the int64 kernel: record i's shot s at bit s % 64 of word s // 64 of row i.
    """
    from . import frame_packed
    from .program import _FramePlan, _FrameStream, _chain, _frame_block_size, _init_sampled_noise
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
    stream.seed = np.uint64(seed)
    stream.chain = _chain()
    stream.next_hit = np.zeros(stream.modes.shape[0], dtype=np.int64)
    _init_sampled_noise(stream.rng, np.uint64(seed), stream.modes, stream.log_q, shots, stream.next_hit)
    if stream.chain is not None:
        stream.rng[0] = stream.seed
    rec_lo, _, _ = frame_packed.PackedFrameShots(stream, None).next(shots)
    return rec_lo


def build(plan, noise, random_rows: np.ndarray, reference: np.ndarray) -> AffineReference | None:
    """
    The model of the reference outcomes of the plan's circuit, from the noise arrays of its
    _FrameStream (`noise`), its random records in order and one shot's outcomes `reference`, or
    None where it does not apply.
    """
    try:
        if not jit_enabled():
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
    if q == 2:
        return _build_bits(plan, noise, rows, ref0)
    if k == 0:
        return AffineReference(q, n, np.zeros((0, n), dtype=np.int64), ref0)
    m = k + _SLACK
    if k * m * n > _MAX_STEPS or n * m > _MAX_ENTRIES:
        return None
    r0 = ref0[rows]
    for attempt in range(_MAX_TRIES):
        records = _noiseless_shifts(plan, noise, m, _SEED + attempt)
        shots = np.ascontiguousarray(records.T, dtype=np.int64)
        del records
        if not _eliminate_mod(shots, rows, np.int64(q)):
            continue
        columns = np.ascontiguousarray(shots[:k])
        correction = np.empty(n, dtype=np.int64)
        _apply_mod(columns, np.zeros(n, dtype=np.int64), r0, np.int64(q), correction)
        return AffineReference(q, n, columns, (ref0 - correction) % q)
    return None


def _build_bits(plan, noise, rows: np.ndarray, ref0: np.ndarray) -> AffineReference | None:
    """build at q = 2, with A by record from the packed kernel's words (see _solve_bits)."""
    n = ref0.shape[0]
    k = rows.shape[0]
    kw = max((k + 63) >> 6, 1)
    if k == 0:
        return AffineReference(2, n, np.zeros((n, kw), dtype=np.uint64), ref0)
    m = k + _SLACK_Q2
    mw = (m + 63) >> 6
    # Elimination, the product's tables and its work, in words.
    if k * m * (kw + mw) + 2048 * mw * mw + n * mw * 8 * mw > _MAX_STEPS or 2048 * mw * mw > _MAX_ENTRIES:
        return None
    for attempt in range(_MAX_TRIES):
        rec = _noiseless_shifts_packed(plan, noise, m, _SEED + attempt)
        matrix = np.empty((mw * 64, mw), dtype=np.uint64)
        if not _solve_bits(rec, rows, m, mw, np.zeros((m, kw + mw), dtype=np.uint64), matrix):
            continue
        # The kernel's words past shot m are not shots: no combination uses them.
        columns = np.empty((n, kw), dtype=np.uint64)
        slots = np.empty(1 << max(2 * n - 1, 1).bit_length(), dtype=np.int64)
        slots.fill(-1)
        if not _model_bits(rec, n, mw, matrix, k, np.zeros((mw * 8, 256, mw), dtype=np.uint64),
                           np.empty(mw, dtype=np.uint64), slots, columns):
            return None
        # b = o(r0) - A r0 = o(r0) + A r0 over GF(2).
        base = np.empty(n, dtype=np.int64)
        _apply_rows(columns, ref0, ref0[rows], np.zeros(kw, dtype=np.uint64), base)
        return AffineReference(2, n, columns, base)
    return None
