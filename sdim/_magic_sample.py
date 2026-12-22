"""
Drawing blocks of shots of `sdim.magic.MagicSampler`, with a thread count and with fired lists and coins.

`sdim.dem._draw_blocks` draws the blocks of a magic model on numba's thread count. The functions
here draw the same blocks, from the same stream and with the same kernel, on a given number of
threads, and with the walk variant that also lists the fired mechanisms and the coins
(`sdim.dem._sample_chunks_magic_fired`). Each block depends on its own random state only, so the
rows do not depend on the number of threads.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ._lazy_jit import thread_count
from .dem import (_SAMPLE_CHUNK, _SAMPLE_PARALLEL_WORK, _SAMPLE_TASKS_PER_THREAD, FiredMechanisms,
                  _fired_in_index_order, _run_tasks, _sample_chunks_magic, _sample_chunks_magic_fired,
                  _sample_chunks_magic_kept)

__all__ = ["MagicCoins"]

# The most blocks whose rows `draw_kept_rows` holds at once in a task, before it drops the rejected ones.
_KEPT_BLOCKS = 64


class MagicCoins(NamedTuple):
    """
    The coins that `sdim.magic.MagicSampler` drew in each shot, in CSR form.

    A shot whose faults rotate an axis with a non-empty row img gets terms (run, W, A), and for
    each term the sampler draws a coin u_k uniform on Z_q for every gauge column k of the run's
    row kappa' that the shot has not drawn yet (step 3 of `MagicSampler`, sections 6.4 and 15.4
    of `MAGIC.md`). Shot s drew the coins `column[offsets[s]:offsets[s + 1]]`, with the values
    `value[offsets[s]:offsets[s + 1]]`, in the order of the draws. A column is a gauge column of
    the sampler's model in the coordinates of section 15.4, the columns of the rows kappa' of the
    runs. A shot without terms draws no coin.

    A shot's detectors and observables are a function of its fired faults and of these coins
    alone: the other columns enter no term. `MagicSampler._shot(faults, coins.of_shot(s))`
    computes that function.

    Attributes:
        offsets (np.ndarray): int64, length shots + 1.
        column (np.ndarray): int64 gauge columns, distinct within a shot.
        value (np.ndarray): int64 residues mod q.
    """

    offsets: np.ndarray
    column: np.ndarray
    value: np.ndarray

    @property
    def num_shots(self) -> int:
        return len(self.offsets) - 1

    def of_shot(self, shot: int) -> dict:
        """The coins of one shot as a dict {gauge column: value}, in the order of the draws."""
        a, b = int(self.offsets[shot]), int(self.offsets[shot + 1])
        return dict(zip(self.column[a:b].tolist(), self.value[a:b].tolist()))


def no_coins(shots: int) -> MagicCoins:
    """The coins of `shots` shots that drew none."""
    return MagicCoins(np.zeros(shots + 1, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))


def coins_of(raw: tuple) -> MagicCoins:
    """The `MagicCoins` of the walk's (coin_counts, coin_column, coin_value)."""
    counts, column, value = raw
    offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    return MagicCoins(offsets, column, value)


def coin_rows(coins: MagicCoins, lo: int, hi: int) -> MagicCoins:
    """The coins of shots lo .. hi - 1, as copies with offsets that start at 0."""
    a, b = int(coins.offsets[lo]), int(coins.offsets[hi])
    return MagicCoins(coins.offsets[lo:hi + 1] - a, coins.column[a:b].copy(), coins.value[a:b].copy())


def join_coins(parts: list) -> MagicCoins:
    """The coins of several batches of shots, one batch after the other."""
    if len(parts) == 1:
        return parts[0]
    if not parts:
        return no_coins(0)
    starts = np.cumsum([0] + [len(c.column) for c in parts])
    offsets = np.concatenate([parts[0].offsets[:1]] + [c.offsets[1:] + n for c, n in zip(parts, starts)])
    return MagicCoins(offsets, np.concatenate([c.column for c in parts]), np.concatenate([c.value for c in parts]))


def kept_coins(coins: MagicCoins, keep) -> MagicCoins:
    """The coins of the shots s with keep[s], in order."""
    counts = np.diff(coins.offsets)
    entry_keep = np.repeat(keep, counts)
    offsets = np.zeros(int(np.count_nonzero(keep)) + 1, dtype=np.int64)
    np.cumsum(counts[keep], out=offsets[1:])
    return MagicCoins(offsets, coins.column[entry_keep], coins.value[entry_keep])


def check_threads(threads) -> int | None:
    """Reads a `threads` argument: None (numba's thread count) or a positive integer."""
    if threads is None:
        return None
    try:
        import operator
        threads = operator.index(threads)
    except TypeError:
        raise TypeError(f"threads must be None or a positive integer, not {type(threads).__name__}") from None
    if threads < 1:
        raise ValueError(f"threads must be at least 1, not {threads}")
    return threads


def draw(arrays, stream, first: int, det, obs, threads: int | None, fired_arrays=None):
    """
    Fills det and obs from blocks first, first + 1, ... of a stream, as `sdim.dem._draw_blocks` with axes.

    Args:
        arrays: The `sdim.magic._SamplerArrays` of the sampler.
        stream: Its `_BlockStream`.
        first (int): The first block.
        det, obs: Zero arrays of the sampler's dtype, one row per shot.
        threads (int or None): The number of threads, or None for numba's thread count.
        fired_arrays (tuple, optional): (info_mech, always_mech, num_draws): the mechanism of every
            binned and always-on block and how many numbers a firing of each mechanism records.
            With it the walk also lists the fired mechanisms.

    Returns:
        int, or (int, tuple): The block after the last one used, and with `fired_arrays` the raw
            fired lists (counts, mechanism_index, coefficients) of the rows, each shot's
            mechanisms in increasing index, followed by the raw coins (coin_counts, coin_column,
            coin_value) of the rows.
    """
    cost, args = arrays.cost, arrays.bins + arrays.walk
    shots = det.shape[0]
    n_chunks = -(-shots // _SAMPLE_CHUNK)
    states = stream.states(first, n_chunks)
    limit = thread_count() if threads is None else threads
    n_threads = limit if n_chunks > 1 and shots * cost > _SAMPLE_PARALLEL_WORK else 1
    n_tasks = min(n_chunks, n_threads * _SAMPLE_TASKS_PER_THREAD) if n_threads > 1 else 1
    bounds = [n_chunks * i // n_tasks for i in range(n_tasks + 1)]
    parts = [None] * n_tasks
    if fired_arrays is None:
        def task(i):
            _sample_chunks_magic(bounds[i], bounds[i + 1], det, obs, _SAMPLE_CHUNK, states, *args, *arrays.axes)
    else:
        info_mech, always_mech, num_draws = fired_arrays

        def task(i):
            raw = _sample_chunks_magic_fired(bounds[i], bounds[i + 1], det, obs, _SAMPLE_CHUNK, states, *args,
                                             *arrays.axes, info_mech, always_mech)
            _fired_in_index_order(raw[0], raw[1], raw[2], num_draws)
            parts[i] = raw

    _run_tasks(task, n_tasks, n_threads)
    if fired_arrays is None:
        return first + n_chunks
    if n_tasks > 1:
        parts = [tuple(np.concatenate(column) for column in zip(*parts))]
    return first + n_chunks, parts[0]


def fired_lists(raw: tuple, num_draws: np.ndarray, gen_of_draw: tuple) -> FiredMechanisms:
    """
    The `FiredMechanisms` of raw walk lists, with one coefficient per row of each subgroup mechanism.

    The walk records the coefficient of every generator it packed for a subgroup mechanism (its
    rows that change an outcome) and the drawn row for a table mechanism. A row of a subgroup
    mechanism that is not a generator changes no outcome, draws nothing and gets 0.

    Args:
        raw (tuple): (counts, mechanism_index, coefficients) from `draw`.
        num_draws (np.ndarray): Numbers recorded per firing of each mechanism.
        gen_of_draw (tuple): (num_out, slot_ptr, slot): per mechanism the number of coefficients
            to return (its rows, or 1 for a table), and for its recorded numbers the position of
            each among them (CSR over mechanisms).
    """
    counts, mech, coef = raw
    num_out, slot_ptr, slot = gen_of_draw
    offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    out_ptr = np.zeros(len(mech) + 1, dtype=np.int64)
    np.cumsum(num_out[mech], out=out_ptr[1:])
    out = np.zeros(int(out_ptr[-1]), dtype=np.int64)
    in_ptr = np.zeros(len(mech) + 1, dtype=np.int64)
    np.cumsum(num_draws[mech], out=in_ptr[1:])
    n_in = num_draws[mech]
    owner = np.repeat(np.arange(len(mech), dtype=np.int64), n_in)
    within = np.arange(int(in_ptr[-1]), dtype=np.int64) - in_ptr[owner]
    dest = out_ptr[owner] + slot[slot_ptr[mech[owner]] + within]
    out[dest] = coef
    return FiredMechanisms(offsets, mech, out_ptr, out)


def fired_rows(model, fired: FiredMechanisms, shot: int) -> list:
    """
    The faults of one shot of fired lists as pairs (mechanism, coefficients on its rows).

    A table mechanism's drawn row k becomes the coefficients of row k of its table.
    """
    out = []
    a, b = int(fired.offsets[shot]), int(fired.offsets[shot + 1])
    for e in range(a, b):
        m = int(fired.mechanism_index[e])
        coefs = fired.coefficients[int(fired.coefficient_offsets[e]):int(fired.coefficient_offsets[e + 1])]
        table = model.table(m)
        if table is None:
            out.append((m, [int(c) for c in coefs.tolist()]))
        else:
            out.append((m, [int(c) for c in table.coefficients[int(coefs[0])].tolist()]))
    return out


def fired_hypothesis(model, fired: FiredMechanisms):
    """
    The fired faults of every shot as a `sdim.magic.Hypothesis` on the rows of the fault table.

    This is the hypothesis of the genie decoder: the faults that fired. A table mechanism adds
    the coefficients of its drawn row on its rows. Entries with a zero coefficient are dropped.
    """
    from .magic import Hypothesis
    d = model.dimension
    gptr = np.asarray(model.generator_ptr, dtype=np.int64)
    table_index = np.asarray(model.table_index, dtype=np.int64)
    mech = np.asarray(fired.mechanism_index, dtype=np.int64)
    cptr = np.asarray(fired.coefficient_offsets, dtype=np.int64)
    coef = np.asarray(fired.coefficients, dtype=np.int64)
    shots = len(fired.offsets) - 1
    shot_of = np.repeat(np.arange(shots, dtype=np.int64), np.diff(fired.offsets))
    rows, coefs, owners = [], [], []
    is_table = table_index[mech] >= 0
    # Subgroup mechanisms: one coefficient per row, in row order.
    sub = np.flatnonzero(~is_table)
    if len(sub):
        n = cptr[sub + 1] - cptr[sub]
        within = np.arange(int(n.sum()), dtype=np.int64) - np.repeat(np.cumsum(n) - n, n)
        ents = np.repeat(cptr[sub], n) + within
        rows.append(np.repeat(gptr[mech[sub]], n) + within)
        coefs.append(coef[ents])
        owners.append(np.repeat(shot_of[sub], n))
    for e in np.flatnonzero(is_table).tolist():
        m = int(mech[e])
        table = model.table(m)
        row = table.coefficients[int(coef[cptr[e]])]
        rows.append(gptr[m] + np.arange(len(row), dtype=np.int64))
        coefs.append(np.asarray(row, dtype=np.int64))
        owners.append(np.full(len(row), shot_of[e], dtype=np.int64))
    if rows:
        row = np.concatenate(rows)
        c = np.concatenate(coefs) % d
        own = np.concatenate(owners)
    else:
        row = c = own = np.zeros(0, dtype=np.int64)
    keep = c != 0
    row, c, own = row[keep], c[keep], own[keep]
    order = np.lexsort((row, own))
    row, c, own = row[order], c[order], own[order]
    ptr = np.zeros(shots + 1, dtype=np.int64)
    np.cumsum(np.bincount(own, minlength=shots), out=ptr[1:])
    return Hypothesis(ptr, row, c)


def _lane_tasks(n_blocks: int, cost: float, threads) -> tuple:
    """(bounds, n_threads): the first block of every task, and the number of blocks after the last."""
    n_threads = 1
    if n_blocks > 1 and n_blocks * _SAMPLE_CHUNK * cost > _SAMPLE_PARALLEL_WORK:
        n_threads = thread_count() if threads is None else threads
    n_tasks = min(n_blocks, n_threads * _SAMPLE_TASKS_PER_THREAD) if n_threads > 1 else 1
    return [n_blocks * i // n_tasks for i in range(n_tasks + 1)], n_threads


def draw_lanes(plan, cost: float, states, det, obs, threads, bits: int = -1) -> None:
    """
    Fills det and obs, arrays of whole blocks that may hold anything, with the shots of the blocks with these random states.

    Args:
        plan: The `MagicKeptPlan` of the sampler with no masked detector.
        cost (float): The work of a shot, as `sdim.dem._draw_blocks` counts it.
        states (np.ndarray): The random states of the blocks, uint64, shape (blocks, 4).
        det, obs (np.ndarray): 256 rows per block, dense or bit-packed.
        threads (int | None): The number of threads, or None for numba's thread count.
        bits (int): The number of detectors when the rows are bit-packed, else -1.
    """
    from . import _backend
    native, isa = _backend._native(), _backend.native_isa()
    bounds, n_threads = _lane_tasks(len(states), cost, threads)

    def task(i):
        if not native.magic_lane_rows(plan, states, bounds[i], bounds[i + 1], det, obs, isa, bits):
            raise RuntimeError("the rows do not fit the sampler's arrays")

    _run_tasks(task, len(bounds) - 1, n_threads)


def draw_kept(plan, cost: float, states, n_blocks: int, threads):
    """
    The kept shots of `n_blocks` whole blocks with the random states `states`, from a `MagicKeptPlan`.

    Args:
        plan: The `MagicKeptPlan` of the sampler and the masked detectors.
        cost (float): The work of a shot, as `sdim.dem._draw_blocks` counts it.
        states (np.ndarray): The random states of the blocks, uint64, shape (n_blocks, 4).
        n_blocks (int): The number of blocks.
        threads (int | None): The number of threads, or None for numba's thread count.

    Returns:
        tuple: (kept, at, rows): the number of kept shots, then those with a row that is not zero, in
            order: their places among the kept shots (int64) and their rows (uint64, two words each, bit t
            of a row is target t).
    """
    from . import _backend
    native, isa = _backend._native(), _backend.native_isa()
    bounds, n_threads = _lane_tasks(n_blocks, cost, threads)
    n_tasks = len(bounds) - 1
    if n_tasks == 1:
        return native.magic_kept_draw(plan, states, 0, n_blocks, isa)
    parts = [None] * n_tasks

    def task(i):
        parts[i] = native.magic_kept_draw(plan, states, bounds[i], bounds[i + 1], isa)

    _run_tasks(task, n_tasks, n_threads)
    starts = np.cumsum([0] + [part[0] for part in parts])
    return (int(starts[-1]), np.concatenate([part[1] + lo for part, lo in zip(parts, starts.tolist())]),
            np.concatenate([part[2] for part in parts]))


def draw_kept_rows(arrays, stream, first: int, fixed, mask, shape: tuple, dtype, threads):
    """
    `draw_kept` with the compiled Python walk, for any q.

    Args:
        arrays: The `sdim.magic._SamplerArrays` of the sampler.
        stream: Its `_BlockStream`.
        first (int): The first block.
        fixed (np.ndarray): The masked detectors that no axis touches, int64.
        mask (np.ndarray): The masked detectors, int64.
        shape (tuple): (whole blocks, detectors, observables).
        dtype: The dtype of the rows.
        threads (int | None): The number of threads, or None for numba's thread count.

    Returns:
        tuple: (det, obs), the rows of the kept shots.
    """
    n_blocks, nd, no = shape
    n_threads = 1
    if n_blocks > 1 and n_blocks * _SAMPLE_CHUNK * arrays.cost > _SAMPLE_PARALLEL_WORK:
        n_threads = thread_count() if threads is None else threads
    # A task makes its rows in arrays of its own, so the rejected ones are gone before the next task starts.
    n_tasks = max(min(n_blocks, n_threads * _SAMPLE_TASKS_PER_THREAD) if n_threads > 1 else 1,
                  -(-n_blocks // _KEPT_BLOCKS))
    bounds = [n_blocks * i // n_tasks for i in range(n_tasks + 1)]
    states = stream.states(first, n_blocks)
    args = arrays.bins + arrays.walk + arrays.axes
    parts = [None] * n_tasks
    moving = np.setdiff1d(mask, fixed)
    weight = np.zeros(nd, dtype=np.int64)
    weight[fixed] = 1
    weight[moving] = 1 << 32

    def task(i):
        n = bounds[i + 1] - bounds[i]
        det = np.zeros((n * _SAMPLE_CHUNK, nd), dtype=dtype)
        obs = np.zeros((n * _SAMPLE_CHUNK, no), dtype=dtype)
        keep = np.zeros(n * _SAMPLE_CHUNK, dtype=np.uint8)
        _sample_chunks_magic_kept(0, n, det, obs, _SAMPLE_CHUNK, states[bounds[i]:bounds[i + 1]], *args, weight,
                                  moving, keep)
        at = np.flatnonzero(keep)
        parts[i] = det[at], obs[at]

    _run_tasks(task, n_tasks, n_threads)
    if n_tasks == 1:
        return parts[0]
    return tuple(np.concatenate(rows) for rows in zip(*parts))
