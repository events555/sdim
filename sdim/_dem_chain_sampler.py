"""
The DEM sampler on the chain walk of `sdim.dem_chain`, which SDIM_DEM_CHAIN=1 turns on.

`sdim.dem` hands over here when `sdim.dem._CHAIN_STREAM` is true: `DetectorErrorModel.sample` calls
`sample_model`, and a `CompiledDemSampler` becomes a `ChainDemSampler`. The rows have the law of the
default walk and come from another random stream, so a seed gives other rows.
"""

from __future__ import annotations

import operator
import weakref

import numpy as np

from . import _backend
from ._blocks import BLOCK, SMALL_BLOCKS as _SMALL_BLOCKS, block_rows, blocks_for, whole_rows
from .dem import (
    CompiledDemSampler,
    _BlockStream,
    _Rest,
    _SAMPLE_CHUNK,
    _bit_packed_rows,
    _check_bit_packed,
    _fired_rows,
    _join_fired,
    _join_sparse,
    _no_fired,
    _no_sparse,
    _postselect_indices,
    _postselected,
    _sample_threads,
    _sparse_rows,
    _sparsify,
)


# `ChainDemSampler._draw_sparse` draws dense detector rows of at most this many bytes at a time.
_SPARSE_PIECE_BYTES = 1 << 22


def sample_model(dem, shots: int, seed, dtype, postselect, bit_packed: bool) -> tuple:
    """`DetectorErrorModel.sample` on the chain walk, for its checked `shots`, `dtype` and `bit_packed`."""
    if postselect is not None:
        mask = _postselect_indices(postselect, dem.num_detectors)
        # Arrays that own their data, so that the kept rows shrink them in place.
        with _backend._without_pool():
            result = sample_model(dem, shots, seed, dtype, None, False)
        det, obs, discarded = _postselected(result, mask)
        return (_bit_packed_rows(det), _bit_packed_rows(obs), discarded) if bit_packed else (det, obs, discarded)
    nd, no = dem.num_detectors, dem.num_observables
    if bit_packed:
        nd, no, dtype = (nd + 7) // 8, (no + 7) // 8, np.uint8
    det, warm = _backend.output_empty_warm((shots, nd), dtype)
    obs = _backend.output_empty((shots, no), dtype)
    from .dem_chain import ChainWalk
    walk = ChainWalk.of_model(dem)
    if shots:
        walk.draw(_BlockStream(seed), 0, det, obs, bit_packed, warm)
    return det, obs


class ChainDemSampler(CompiledDemSampler):
    """
    A `CompiledDemSampler` that draws its rows with the chain walk of `sdim.dem_chain`.

    The shots come in blocks of 1, 1, 2, 4, ..., 128 shots, then of 256, block c drawn from states
    that depend on the seed and c alone, so consecutive calls continue one stream as those of
    `CompiledDemSampler` do. `fast` is accepted: fast=True and fast=False draw the same rows and
    offer every call. A call that ends inside a block keeps the block's other rows for the next one.
    """

    _on_chain = True

    def __init__(self, dem, seed=None, dtype=np.int64, *, fast: bool = False):
        super().__init__(dem, seed, dtype)
        if fast:
            self._fast = True

    def _refuse_fast(self, what: str) -> None:
        """The chain walk offers every call with fast=True."""

    def _chain(self):
        """The sampler's `sdim.dem_chain.ChainWalk`, made on first use. Call only for a model with mechanisms."""
        walk = self._walk[0]
        if walk is None:
            with self._made_lock:
                walk = self._walk[0]
                if walk is None:
                    from .dem_chain import ChainWalk
                    # The walk reads the sampler through a weak reference: the sampler holds the walk, and
                    # a cycle would keep both (and the model's packed arrays) until the next collection.
                    ref = weakref.ref(self)

                    def source():
                        sampler = ref()
                        info_mech, always_mech, _ = sampler._flat()[1]
                        return sampler._arrays, np.concatenate((info_mech, always_mech))

                    core = self._core
                    if core is not None and core.chain() is not None:
                        walk = ChainWalk.from_core(core, self._dimension, self._num_detectors, self._num_observables,
                                                   lambda: ref()._flat()[1][2], source)
                    else:
                        arrays, mech = source()
                        walk = ChainWalk(arrays, mech, self._num_detectors, self._num_observables,
                                         self._flat()[1][2])
                    # Made whole, then published: another thread sees None or the walk.
                    self._walk[0] = walk
        return walk

    def _kept(self):
        """The `_Rest` of the last block, or None. Call with the lock."""
        return self._rest

    def _draw(self, block: int, det, obs, packed, warm: bool = False) -> int:
        """
        Writes every row of det and obs from blocks block, block + 1, ... of the stream with the
        sampler's chain walk (bit-packed rows when `packed` is not None). Returns the next block.
        """
        core = self._core
        if core is not None and block < _SMALL_BLOCKS and det.shape[0] <= block_rows(block):
            # One block of the first 256 shots (a small call at the start of the stream, as most
            # samplers that draw once make): the core walks it from its own key, without the
            # stream's states or the ChainWalk object, and draws the same rows.
            if core.draw_block(block, det, obs, packed is not None, _backend.native_isa() or ""):
                return block + 1
        # A serial native draw needs only the core's existing plan, not the Python walk or JIT kernels.
        if core is not None and self._walk[0] is None:
            plan = core.chain()
            shots = det.shape[0]
            count = blocks_for(block, shots)
            serial = plan is not None and _sample_threads(count, shots, core.cost) == 1
            native = _backend._native_chain() if serial else None
            if native is not None:
                states = self._stream.states(block, count)
                if native.chain_walk(plan, block, 0, count, states, det, obs, packed is not None,
                                     _backend.native_isa(), warm):
                    return block + count
        return self._chain().draw(self._stream, block, det, obs, packed is not None, warm)

    def sample(self, shots: int, return_fired: bool = False, *, postselect=None, bit_packed: bool = False):
        shots = operator.index(shots)
        if shots < 0:
            raise ValueError(f"cannot draw {shots} shots")
        if bit_packed:
            _check_bit_packed(self._dimension)
            if postselect is not None or return_fired:
                result = self.sample(shots, return_fired, postselect=postselect)
                return (_bit_packed_rows(result[0]), _bit_packed_rows(result[1])) + tuple(result[2:])
        if postselect is not None:
            mask = _postselect_indices(postselect, self._num_detectors)
            # Arrays that own their data, so that the kept rows shrink them in place.
            with _backend._without_pool():
                result = self.sample(shots, return_fired)
            return _postselected(result, mask)
        if return_fired:
            return self._sample_fired(shots)
        core = self._core
        if (not bit_packed and core is not None and 0 < shots <= _SAMPLE_CHUNK
                and self._rest is None and self._next_block < _SMALL_BLOCKS):
            # Whole blocks among the first 256 shots (a first small call, as most samplers that draw
            # once make): the core makes the rows and walks them, with the rows of the steps below.
            with self._lock:
                block = self._next_block
                if self._rest is None and block < _SMALL_BLOCKS and self._live:
                    got = core.draw_first(block, shots, self._dtype, _backend.native_isa() or "")
                    if got is not None:
                        det, obs, self._next_block = got
                        return det, obs
        # With bit_packed, the rows are bit-packed and `packed` is the number of detectors.
        packed = self._num_detectors if bit_packed else None
        dtype = np.dtype(np.uint8) if bit_packed else self._dtype
        nd = (self._num_detectors + 7) // 8 if bit_packed else self._num_detectors
        no = (self._num_observables + 7) // 8 if bit_packed else self._num_observables
        if not self._live:
            return np.zeros((shots, nd), dtype=dtype), np.zeros((shots, no), dtype=dtype)
        # The walk writes every row.
        det, warm = _backend.output_empty_warm((shots, nd), dtype)
        obs = _backend.output_empty((shots, no), dtype)
        self._sample_rows(det, obs, packed, warm)
        return det, obs

    def sample_into(self, detectors: np.ndarray, observables: np.ndarray) -> None:
        for name, a, width in (("detectors", detectors, self._num_detectors),
                               ("observables", observables, self._num_observables)):
            if type(a) is not np.ndarray or a.ndim != 2 or a.shape[1] != width or a.dtype != self._dtype:
                raise ValueError(f"{name} must be a NumPy array of shape (shots, {width}) and dtype {self._dtype}")
            if not (a.flags.c_contiguous and a.flags.aligned and a.flags.writeable):
                raise ValueError(f"{name} must be C-contiguous, aligned and writable")
        if len(detectors) != len(observables):
            raise ValueError("detectors and observables must have the same number of shots")
        if np.shares_memory(detectors, observables):
            raise ValueError("detectors and observables must not overlap")
        if not self._live:
            detectors.fill(0)
            observables.fill(0)
            return
        # The walk and the rows kept from the last block write every row.
        self._sample_rows(detectors, observables, None)

    def _sample_rows(self, det, obs, packed, warm: bool = False) -> None:
        """
        Fill the output rows, keeping only the unused part of the last block. `warm` says that every
        page of det was touched before (see `_output_empty`).
        """
        shots = len(det)
        if not self._live or shots == 0:
            return
        with self._lock:
            block, rest = self._next_block, self._kept()
            done = 0
            if rest is not None:
                done = min(shots, rest.size - rest.used)
                (rest.take_bit_packed if packed is not None else rest.take_dense)(det[:done], obs[:done])
                rest = rest.advanced(done)
            whole = whole_rows(block, shots - done)
            if whole == shots:
                block = self._draw(block, det, obs, packed, warm)
                done = shots
            elif whole:
                block = self._draw(block, det[done:done + whole], obs[done:done + whole], packed, warm)
                done += whole
            if done < shots:
                rest_det = np.empty((block_rows(block), det.shape[1]), dtype=det.dtype)
                rest_obs = np.empty((block_rows(block), obs.shape[1]), dtype=obs.dtype)
                block = self._draw(block, rest_det, rest_obs, packed)
                det[done:] = rest_det[:shots - done]
                obs[done:] = rest_obs[:shots - done]
                rest = _Rest(rest_det, None, rest_obs, shots - done, packed)
            # The stream moves on only here, so a call that raised above (an interrupt, say) left it as it was.
            self._next_block, self._rest = block, rest

    def _sample_fired(self, shots: int) -> tuple:
        """
        `sample` with the fired lists: (det, obs, fired) for the next `shots` samples of the stream.

        The steps are those of `sample`. The rows kept from the last block
        need their lists too. They are kept with the block they belong
        to, so lists left by an earlier call are used only while that
        block is still the one in `_rest`. Otherwise the block is drawn
        again from its state, which gives the same rows and their lists.
        """
        if not self._live or shots == 0:
            return (np.zeros((shots, self._num_detectors), dtype=self._dtype),
                    np.zeros((shots, self._num_observables), dtype=self._dtype), _no_fired(shots))
        # The walk writes every row.
        det = _backend.output_empty((shots, self._num_detectors), self._dtype)
        obs = _backend.output_empty((shots, self._num_observables), self._dtype)
        walk = self._chain()
        parts = []
        with self._lock:
            block, rest, rest_fired = self._next_block, self._kept(), self._rest_fired
            done = 0
            if rest is not None:
                used = rest.used
                if rest_fired is None or rest_fired[0] != block - 1:
                    again_det = np.zeros((rest.size, self._num_detectors), dtype=self._dtype)
                    again_obs = np.zeros((rest.size, self._num_observables), dtype=self._dtype)
                    rest_fired = (block - 1, walk.draw_fired(self._stream, block - 1, again_det, again_obs)[1])
                done = min(shots, rest.size - used)
                rest.take_dense(det[:done], obs[:done])
                parts.append(_fired_rows(rest_fired[1], used, used + done))
                rest = rest.advanced(done)
            whole = whole_rows(block, shots - done)
            if whole:
                block, fired = walk.draw_fired(self._stream, block, det[done:done + whole], obs[done:done + whole])
                parts.append(fired)
                done += whole
            if done < shots:
                rest_det = np.zeros((block_rows(block), self._num_detectors), dtype=self._dtype)
                rest_obs = np.zeros((block_rows(block), self._num_observables), dtype=self._dtype)
                block, fired = walk.draw_fired(self._stream, block, rest_det, rest_obs)
                rest_fired = (block - 1, fired)
                det[done:] = rest_det[:shots - done]
                obs[done:] = rest_obs[:shots - done]
                parts.append(_fired_rows(fired, 0, shots - done))
                rest = _Rest(rest_det, None, rest_obs, shots - done)
            # As in `sample`, the stream moves on only after everything above went through.
            self._next_block, self._rest, self._rest_fired = block, rest, rest_fired if rest is not None else None
        return det, obs, _join_fired(parts)

    def _sample_sparse(self, shots: int, return_fired: bool) -> tuple:
        """
        `sample_sparse` without the mask: (sparse, obs), or (sparse, obs, fired), for the next `shots` samples.

        The steps are those of `_sample_fired`: rows left in the last
        block, then whole blocks, then one more block whose unused rows
        stay in the sampler, as sparse rows. The fired lists of rows left
        by a call that did not record them come from drawing that block
        again.
        """
        obs = np.zeros((shots, self._num_observables), dtype=self._dtype)
        if not self._live or shots == 0:
            sparse = _no_sparse(shots, self._dtype)
            return (sparse, obs, _no_fired(shots)) if return_fired else (sparse, obs)
        dtype = self._dtype
        parts = []
        fired_parts = []
        with self._lock:
            block, rest, rest_fired = self._next_block, self._kept(), self._rest_fired
            done = 0
            if rest is not None:
                used = rest.used
                if return_fired and (rest_fired is None or rest_fired[0] != block - 1):
                    again_obs = np.zeros((rest.size, self._num_observables), dtype=dtype)
                    rest_fired = (block - 1, self._draw_sparse(block - 1, again_obs, True)[2])
                done = min(shots, rest.size - used)
                parts.append(rest.take_sparse(done, obs[:done]))
                if return_fired:
                    fired_parts.append(_fired_rows(rest_fired[1], used, used + done))
                rest = rest.advanced(done)
            whole = whole_rows(block, shots - done)
            if whole:
                block, rows, fired = self._draw_sparse(block, obs[done:done + whole], return_fired)
                parts.extend(rows)
                fired_parts.append(fired)
                done += whole
            if done < shots:
                rest_obs = np.zeros((block_rows(block), self._num_observables), dtype=dtype)
                block, (sparse,), fired = self._draw_sparse(block, rest_obs, return_fired)
                parts.append(_sparse_rows(sparse, 0, shots - done))
                obs[done:] = rest_obs[:shots - done]
                if return_fired:
                    rest_fired = (block - 1, fired)
                    fired_parts.append(_fired_rows(fired, 0, shots - done))
                rest = _Rest(None, sparse, rest_obs, shots - done)
            # As in `sample`, the stream moves on only after everything above went through.
            self._next_block, self._rest = block, rest
            if return_fired:
                self._rest_fired = rest_fired if rest is not None else None
        sparse = _join_sparse(parts, dtype)
        return (sparse, obs, _join_fired(fired_parts)) if return_fired else (sparse, obs)

    def _draw_sparse(self, block: int, obs, record: bool) -> tuple:
        """
        Sparse detector rows of blocks block, block + 1, ... into which obs takes the observables, and
        the fired lists with `record`: (the next block, the rows as one SparseDetectors per piece,
        the FiredMechanisms or None). The detectors are drawn as dense rows of about
        `_SPARSE_PIECE_BYTES` at a time, whole blocks but for the last piece, and made sparse.
        """
        walk = self._chain()
        shots = obs.shape[0]
        width = max(1, self._num_detectors * self._dtype.itemsize)
        step = max(1, _SPARSE_PIECE_BYTES // (width * BLOCK)) * BLOCK
        parts, fired_parts = [], []
        lo = 0
        while lo < shots:
            hi = shots if shots - lo <= step else lo + max(whole_rows(block, step), block_rows(block))
            det = np.empty((hi - lo, self._num_detectors), dtype=self._dtype)
            if record:
                block, fired = walk.draw_fired(self._stream, block, det, obs[lo:hi])
                fired_parts.append(fired)
            else:
                block = walk.draw(self._stream, block, det, obs[lo:hi], False)
            parts.append(_sparsify(det))
            lo = hi
        if len(parts) > 1:
            parts = [_join_sparse(parts, self._dtype)]
        return block, parts, (_join_fired(fired_parts) if record else None)
