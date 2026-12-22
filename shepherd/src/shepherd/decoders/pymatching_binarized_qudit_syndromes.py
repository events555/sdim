"""
pymatching_binarized_qudit_syndromes.py -- the "pymatching" decoder: minimum-weight perfect
matching on binarized qudit syndromes, with the matched edges lifted back to Z_q.

PyMatching works over Z_2, so it is given only *which* detectors fired (value != 0 mod q), not by
how much. Compiling and decoding go like this:

1. `dem.to_lines()` splits every mechanism into independent line mechanisms: with probability pi
   a line adds a * v to the detectors and observables, with a uniform on Z_q.
2. A line touching one or two detectors is an edge (one detector: an edge to the boundary). A line
   touching three or more (a "hyperedge") is written, if possible, as a sum of multiples of edges
   that already exist, and its probability is added to theirs, like stim's decompose_errors.
   The `hyperedges` setting says what happens to lines that cannot be split this way.
3. Lines on the same pair of detectors become one matching edge. Its weight is
   log((1 - t) / t), where t is the chance that at least one of those lines makes a non-zero shift
   (a line does so with probability pi * (q - 1) / q). The most likely line gives the edge's
   coefficients: which multiple of the shift lands on each endpoint and on each observable.
4. To decode a shot, PyMatching matches the detectors that fired. The matched edges form a forest,
   and their powers are found by peeling it from the leaves. At a leaf detector with residual r and
   one remaining edge e, the power is a = r / e[leaf] mod q. That multiple of e is subtracted from
   the residuals of both of e's endpoints, the edge is removed, and the next leaf is peeled. The
   prediction is the sum of a * e[observables] over all matched edges. PyMatching is called once
   per distinct syndrome of a call, and a numba kernel (`_lift_pass`) then peels the matchings of all shots at once.
   At q = 2 the peeling gives every matched edge power 1, so where nothing rounds an edge weight
   to zero `decode_shots` asks PyMatching's `decode_batch` for the whole block instead, with the
   same predictions (see `CompiledMatchingDecoder._decode_batch`). With sdim's native module
   `decode_match` first solves each shot's matching itself, and predicts it unless corrections of
   the same least weight move the observables differently. (Without the module `presolve` predicts
   the shots whose matching is provably unique, and only those matched wholly to the boundary when
   the edges' observables are not a coboundary.) The others are matched on a cheaper graph, and a certificate (`_certify.py`) proves per shot that the
   prediction is the one `_decode_batch` gives; the shots it cannot prove are decoded again by
   `_decode_batch`'s graph (see `CompiledMatchingDecoder._decode_certified`). The `fast` setting, off by
   default, makes that call cheaper, and can then change the prediction of a shot that has two
   or more corrections of minimum weight (see `MatchingDecoder`).
5. Binarizing loses the syndrome values while matching. For q > 2 the detectors that fired need
   not pair up the way their values do (an edge moves +a to one end and -a to the other, so it
   cannot explain D3=2, D5=2), and peeling can then leave a non-zero residual. That residual is a
   syndrome too, so it is matched and peeled again, up to `matching_passes` times in all. On the
   qudit repetition code in the tests, a second pass cuts the logical error rate about 4x.

Limitations:
- Not the decoder for large q. Use "union_find" there. Binarizing keeps which detectors fired and
  drops their values, and at large q almost every fired mechanism of rank 2 lights three
  detectors whose values add to zero, which matching cannot pair. This decoder compiles and
  decodes at any prime q below 2**31 (see the `edges` setting), but from distance 7 on it is
  worse than not decoding at large q. Logical error rates on circuit-level surface codes at
  p = 0.003:
    distance 5, lines, 200,000 shots: 0.037 at q = 3, 0.072 at q = 5, 0.092 at q = 7 and 0.121
      at q = 17, against 0.112, 0.127, 0.134 and 0.145 without decoding. Union-find on the same
      model gives 0.0004, 0.0013, 0.0002 and 0.003 (1,000 to 10,000 shots).
    distance 5, generators, 20,000 shots: 0.146 at q = 65537 and 0.147 at q = 2147483629,
      against 0.155 and 0.151 without decoding.
    distance 7, large q: 0.29 to 0.30, against 0.25 to 0.275 without decoding.
    distance 11, large q: 0.69 to 0.77, against 0.49 to 0.54 without decoding.
    distance 7, q = 257, 2,000 shots: 596 errors on lines and 577 on generators, against 547
      without decoding.
- Even with re-matching, this decoder is not optimal for qudits. Detection events whose values
  add to zero mod q (D0=D1=D2=1 at q = 3) need no boundary, but their binarized count is odd, so
  matching sends one of them to the boundary anyway.
  Two faults on edges that share a detector make such a triple whenever their powers do not
  cancel there, which at q > 2 is most of the time. So some pairs of faults fail at any code
  distance: the logical error rate grows about as p**2 and rises with the distance and with q,
  where union-find falls. On the circuit-level surface memory at p = 0.005 (10,000 shots),
  q = 3: 0.015, 0.021 and 0.044 at distance 3, 5 and 7, against 0.009, 0.005 and 0.001 for
  union-find (q = 2: 0.010, 0.005 and 0.001). Use "union_find" for qudit circuits; this decoder
  is for q = 2 and for comparison.
- A shot whose fired detectors have odd parity in a component with no boundary cannot be matched.
  It is predicted as "no logical shift" (and will usually count as an error).
- to_lines makes (q**k - 1) / (q - 1) lines from a rank-k mechanism, and an N2 mechanism has rank
  up to 4, so compiling from lines gets slow for large q. The `edges` setting switches step 1 to
  `dem.to_generator_lines()`, whose size does not depend on q (see `MatchingDecoder`).
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import TYPE_CHECKING

import numpy as np

try:
    import pymatching
except ImportError as e:
    raise ImportError(
        "The 'pymatching' decoder needs PyMatching. Install it with: pip install -e \".[mwpm]\""
    ) from e

from sdim.dem import _merge_pair, _mod_inverse, merge_subgroup_probabilities

from shepherd.decoder import CompiledDecoder, Decoder
from shepherd.decoders._jit import _kernel, jit_enabled
from shepherd.decoders.edges import AUTO_MAX_LINES_PER_MECHANISM, check_edges, edge_model, has_tables
from shepherd.decoders.edges import resolve_edges, resolved_settings
from shepherd.decoders.edges import edge_sources
from shepherd.decoders._certify import _BUCKET, _MAX_PRESOLVED, _masks, certify, coboundary
from shepherd.decoders._certify import integer_weights, presolve, tables
from shepherd.decoders._matching_edges import matching_edge_arrays, native_matching_edges

if TYPE_CHECKING:
    from sdim.dem import DetectorErrorModel

HYPEREDGE_MODES = ("decompose", "drop", "raise")

# Probabilities are clipped to [_MIN_Q, 1/2] before taking weights, so that weights are finite and
# non-negative.
_MIN_Q = 1e-300


def _canonical(gen: dict[int, int], d: int) -> tuple[tuple[int, int], ...]:
    """The line spanned by `gen`, as a hashable key: sorted, reduced mod q, first coefficient 1."""
    items = tuple(gen.items())
    if items and items[0][1] == 1:
        # The lines of `edge_model` are in this form already (`_canonical_slow` gives them back).
        previous = -1
        for t, v in items:
            if type(v) is not int or not 0 < v < d or not t > previous:
                break
            previous = t
        else:
            return items
    return _canonical_slow(gen, d)


def _canonical_slow(gen: dict[int, int], d: int) -> tuple[tuple[int, int], ...]:
    """`_canonical` for any `gen`: sorts, reduces and scales it."""
    items = sorted((t, v % d) for t, v in gen.items() if v % d)
    if not items:
        return ()
    inv = pow(items[0][1], -1, d)
    return tuple((t, v * inv % d) for t, v in items)


class CompiledMatchingDecoder(CompiledDecoder):
    """
    A PyMatching graph for one DEM, plus each edge's coefficients mod q for lifting the result.

    Equal syndromes always get equal predictions (PyMatching is deterministic), so the worker may
    decode each distinct syndrome once.

    `approximate_tables` is True when the DEM had a table mechanism, which the graph holds as
    first-order lines (see decoders/edges.py).

    `fast` is the setting of `MatchingDecoder`: True gives PyMatching only the edges' own
    observables as fault ids (see `_decode_batch`).
    """

    # A decoder pickled before the attribute existed was built from a model without tables.
    approximate_tables = False
    # A decoder pickled before the attribute existed decodes as the default.
    fast = False

    # decode_shots converts every block to int64 before any arithmetic (`_residuals`), so the
    # worker passes the sampler's narrow arrays without an int64 copy of its own.
    takes_narrow_detections = True
    # The line of the compiled model behind each edge, and its power per unit power of the edge
    # (see `edges.edge_sources`). `compile_decoder_for_dem` keeps its model in `_lines_model`,
    # and `_find_edge_lines` sets them from it on the first `decode_shots_with_lines` call or
    # when the decoder is pickled, so a decoder that never names its lines never pays for them.
    # None on a decoder built directly or pickled before they existed: `decode_shots_with_lines`
    # then refuses.
    edge_line = None
    edge_line_scale = None
    _lines_model = None

    def __init__(self, *, dimension: int, num_detectors: int, num_observables: int,
                 edge_u: np.ndarray, edge_cu: np.ndarray, edge_v: np.ndarray, edge_cv: np.ndarray,
                 edge_obs: np.ndarray, edge_weight: np.ndarray, num_dropped_hyperedges: int = 0,
                 matching_passes: int = 4, fast: bool = False, _columns=None):
        self.dimension = dimension
        self.matching_passes = matching_passes
        self.fast = bool(fast)
        self.num_detectors = num_detectors
        self.num_observables = num_observables
        # Edge k joins detector edge_u[k] to detector edge_v[k] (-1 = the boundary). When its line
        # fires with power a, it adds a * edge_cu[k] to edge_u[k], a * edge_cv[k] to edge_v[k],
        # and a * edge_obs[k] to the observables.
        self.edge_u, self.edge_cu = edge_u, edge_cu
        self.edge_v, self.edge_cv = edge_v, edge_cv
        self.edge_obs = edge_obs
        self.edge_weight = edge_weight
        self.num_dropped_hyperedges = num_dropped_hyperedges   # for inspection only
        self._build(_columns)

    def _build(self, columns=None) -> None:
        """
        Derived state: the PyMatching graph, and the arrays the lifting kernel reads, which
        `_build_lift` makes on first use. Rebuilt after unpickling, so a decoder pickled by an
        older version gets them too. `columns`: what `graph_columns` gives for these edges, when
        the caller has it (`compile_decoder_for_dem`).
        """
        if not self._build_native(columns):
            self._batch = _batch_applies(self)
            self._matching = _matching_graph(self)
            # PyMatching wants syndromes of exactly its own length, which ends at the last
            # detector that has an edge. Detectors without edges can never be matched, so they
            # are left out.
            self._num_nodes = self._matching.num_detectors
            has_edge = np.zeros(self.num_detectors, dtype=bool)
            has_edge[self.edge_u] = True
            has_edge[self.edge_v[self.edge_v >= 0]] = True
            self._matchable = has_edge[:self._num_nodes]
        # The graph with the observables as its only fault ids and `certify`'s tables, made on
        # the first block that `_decode_certified` may decode once they pay (`_worth_building`):
        # None until then, False when it may not.
        self._certified = None
        # `decode_match`'s tables, made with them, or None without sdim's native kernels.
        self._near = None
        # Seconds per shot of the last blocks decoded by `_decode_certified` and by
        # `_decode_batch` alone, which `_certifies` weighs (None until measured), the blocks
        # seen, whether a block was decoded each way, the seconds `_decode_batch` took in all,
        # whether the observables are a coboundary (None until `_worth_building` asks), the
        # seconds per shot of `_decode_batch`'s first block and the small blocks handed out
        # (`_block_shots`).
        self._costs = [None, None, 0, False, False, 0.0, None, None, 0]

    def _build_native(self, found=None) -> bool:
        """
        `_build`'s `_batch`, `_matching`, `_num_nodes` and `_matchable` from one call to
        sdim._native (`graph_columns` in native/src/dem_edges.cpp, the steps of `_batch_applies`
        and `_graph_from_columns` with the same results) and PyMatching's check-matrix loader,
        which gives the graph `_graph_edge_by_edge` builds (`_graph_from_check_matrix`). False,
        having set nothing, where it does not apply: no native module, or edges that are not
        C-contiguous 1-D int64 nodes and coefficients, float64 weights and int64 observables, or
        that the native call leaves to `_build`. `found`: that call's result, when the caller has
        it.
        """
        if found is None:
            found = self._native_columns()
        return found is not None and self._load_native(found)

    def _native_columns(self):
        """
        What sdim._native's `graph_columns` gives for this decoder's edges, or None: no native
        module, edges of other types than `_build_native` names, or edges that call refuses.
        """
        u, cu, v, cv, w, obs = (self.edge_u, self.edge_cu, self.edge_v, self.edge_cv, self.edge_weight,
                                self.edge_obs)
        nd, no = self.num_detectors, self.num_observables
        if not (type(u) is type(cu) is type(v) is type(cv) is type(w) is type(obs) is np.ndarray
                and u.dtype == cu.dtype == v.dtype == cv.dtype == obs.dtype == np.int64
                and w.dtype == np.float64 and type(nd) is int and type(no) is int and 0 < nd < 2 ** 62
                and 0 <= no < 2 ** 62 and type(self.dimension) is int
                and all(a.flags.c_contiguous for a in (u, cu, v, cv, w, obs))):
            return None
        graph_columns = getattr(_sdim_native(), "graph_columns", None)
        if graph_columns is None:
            return None
        return graph_columns(u, cu, v, cv, w, obs, nd, no, self.dimension == 2, _MAX_EDGE_WEIGHT)

    def _load_native(self, found) -> bool:
        """`_build_native` from what `graph_columns` gave for this decoder's edges."""
        batch, nodes, has_edge = found[0], found[4], found[8]
        no = self.num_observables
        matching = _native_columns_graph(found, self.edge_weight)
        if batch:
            matching.ensure_num_fault_ids(no if self.fast else max(no, _BATCH_MIN_FAULT_IDS))
        self._batch = batch
        self._matching = matching
        self._num_nodes = nodes
        self._matchable = has_edge if nodes == self.num_detectors else has_edge[:nodes]
        return True

    def __getattr__(self, name: str):
        # Only called for a missing attribute: the lift's arrays before their first use.
        if name in _LIFT:
            self._build_lift()
            return self.__dict__[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def _build_lift(self) -> None:
        """
        The arrays the lifting kernel and `_certify.tables` read (`_LIFT`). At q = 2 most decoders
        decode every block with `decode_batch`, so they are made on first use, not by `_build`.
        Two threads may both make them; each publishes complete arrays, all at once, so no
        thread reads an array another is still filling.
        """
        d = self.dimension
        # The kernel finds the edge of a matched pair (u, v) in u's adjacency list: entries
        # adj_start[u] .. adj_start[u + 1] - 1 of adj_other (the other end, -1 for the
        # boundary) and adj_edge (the edge index). Every edge is listed at both of its ends.
        # "disallow" above refuses a second edge on the same pair, so the lookup is unique.
        edge_u = np.ascontiguousarray(self.edge_u, dtype=np.int64)
        edge_v = np.ascontiguousarray(self.edge_v, dtype=np.int64)
        lift = self._native_lift(edge_u, edge_v)
        if lift is None:
            inner = np.flatnonzero(edge_v >= 0)
            ends = np.concatenate([edge_u, edge_v[inner]])
            order = np.argsort(ends, kind="stable")
            adj_start = np.zeros(self.num_detectors + 1, dtype=np.int64)
            np.cumsum(np.bincount(ends, minlength=self.num_detectors), out=adj_start[1:])
            # Coefficients reduced mod q (the same residues as the stored ones, so every product
            # in the kernel is below q**2 < 2**62), and each edge's inverse coefficient at both
            # ends, 0 where there is none (the boundary end, or a coefficient that shares a
            # factor with q).
            coef_u = np.ascontiguousarray(np.asarray(self.edge_cu, dtype=np.int64) % d)
            coef_v = np.ascontiguousarray(np.asarray(self.edge_cv, dtype=np.int64) % d)
            lift = (adj_start, np.concatenate([edge_v, edge_u[inner]])[order],
                    np.concatenate([np.arange(len(edge_u), dtype=np.int64), inner])[order],
                    coef_u, coef_v, _inverses_of(coef_u, d), _inverses_of(coef_v, d),
                    np.ascontiguousarray(
                        np.asarray(self.edge_obs, dtype=np.int64).reshape(len(edge_u), self.num_observables) % d))
        # Every array is finished before any is published, and all are published by one
        # dict update, so a thread that reads them sees none of them or all of them, complete.
        adj_start, adj_other, adj_edge, coef_u, coef_v, inv_u, inv_v, obs = lift
        self.__dict__.update({
            "_adj_other": adj_other,
            "_adj_edge": adj_edge,
            "_adj_start": adj_start,
            "_edge_u": edge_u,
            "_edge_v": edge_v,
            "_coef_u": coef_u,
            "_coef_v": coef_v,
            "_inv_u": inv_u,
            "_inv_v": inv_v,
            "_obs": obs,
        })

    def _native_lift(self, edge_u: np.ndarray, edge_v: np.ndarray):
        """
        `_build_lift`'s arrays after edge_u and edge_v (contiguous int64) from sdim's native module
        (`decode_lift`, the same values), or None: no such kernel, arguments it does not take, or
        an edge with an end out of range, which the NumPy steps refuse as before.
        """
        native = _native_lift()
        d, nd, no = self.dimension, self.num_detectors, self.num_observables
        cu, cv, obs = self.edge_cu, self.edge_cv, self.edge_obs
        m = len(edge_u)
        if (native is None or type(d) is not int or not 0 < d < 1 << 63 or type(nd) is not int
                or not 0 <= nd < 1 << 62 or type(no) is not int or not 0 <= no < 1 << 62
                or edge_u.ndim != 1 or edge_v.shape != (m,)
                or not all(isinstance(a, np.ndarray) and a.dtype == np.int64 and a.flags.c_contiguous
                           for a in (cu, cv, obs))
                or cu.shape != (m,) or cv.shape != (m,) or obs.size != m * no):
            return None
        found = native(nd, d, edge_u, edge_v, cu, cv, obs.reshape(-1))
        if found is None:
            return None
        return found[:7] + (found[7].reshape(m, no),)

    @staticmethod
    def _key(u: int, v: int) -> tuple[int, int]:
        """A matched pair (u, v) as (lower, higher), or as (detector, -1) for the boundary."""
        if u < 0:
            u, v = v, u
        return (u, v) if v < 0 else (min(u, v), max(u, v))

    def __getstate__(self) -> dict:
        # The pickle carries the edges' lines, not the model they are read from.
        self._find_edge_lines()
        state = self.__dict__.copy()
        for k in _DERIVED:
            state.pop(k, None)
        state.pop("_lines_model", None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._build()

    def _find_edge_lines(self) -> None:
        """
        Sets `edge_line` and `edge_line_scale` from the model `compile_decoder_for_dem` kept, once,
        and then drops the model. Each edge's key is the one `compile_decoder_for_dem` built it
        from: its one or two detectors and its observables (at num_detectors + o) with their
        coefficients, by increasing target. Does nothing when there is no model to read.
        """
        dem = self.__dict__.get("_lines_model")
        if dem is None:
            return
        nd = self.num_detectors
        obs_rows = np.asarray(self.edge_obs, dtype=np.int64).reshape(len(self.edge_u), self.num_observables)
        keys = [tuple(sorted([(u, cu)] + ([(v, cv)] if v >= 0 else [])
                             + [(nd + o, c) for o, c in enumerate(obs) if c]))
                for u, cu, v, cv, obs in zip(*(np.asarray(a, dtype=np.int64).tolist() for a in (
                    self.edge_u, self.edge_cu, self.edge_v, self.edge_cv)), obs_rows.tolist())]
        line, scale = edge_sources(dem, keys)
        # Threads may make the first call together. Each one that still sees the model reads the
        # same lines, `edge_line` is set after `edge_line_scale` (a reader that sees it sees both),
        # and the model goes last, so no thread finds neither the model nor the lines.
        self.edge_line_scale = scale
        self.edge_line = line
        self.__dict__.pop("_lines_model", None)

    def decode_shots(self, detections: np.ndarray) -> np.ndarray:
        """
        Matches and lifts every shot, up to `matching_passes` times (see the module docstring).

        Args:
            detections: (shots, num_detectors) array of detector values, of any integer dtype.
                Values are taken mod q.

        Returns:
            (shots, num_observables) int64 array of predicted observable shifts mod q.

        Raises:
            KeyError: PyMatching matched a pair of nodes that no edge joins.
            ValueError: `detections` is not (shots, num_detectors), or an edge coefficient has
                no inverse mod q (q is not prime).
        """
        _check_shape(detections, self.num_detectors)
        shots = detections.shape[0]
        out = np.zeros((shots, self.num_observables), dtype=np.int64)
        if self._num_nodes == 0 or self.num_observables == 0:
            return out
        # Blocks of shots, so that the int64 residuals and the fired masks take about
        # _BLOCK_ENTRIES entries whatever the batch size.
        step = max(1, _BLOCK_ENTRIES // max(1, detections.shape[1]))
        # `_decode_certified` keeps no int64 arrays of a block, so it takes larger ones.
        wide = step * _CERTIFIED_BLOCK
        buffer = None
        start = 0
        while start < shots:
            certified = self._batch and self._certifies(shots - start, start == 0)
            size = wide if certified else self._block_shots(step, shots - start)
            stop = start + size
            block = detections[start:stop]
            begin, start = start, stop
            if self._batch:
                began = time.perf_counter()
                if certified:
                    if buffer is None:
                        width = -(-self._num_nodes // 8)
                        rows = min(wide, shots)
                        buffer = (np.empty((rows, width), dtype=np.uint64),
                                  np.empty((rows, -(-width // 8)), dtype=np.uint64))
                    done = self._decode_certified(block, buffer, out[begin:stop])
                else:
                    fired = _fired_mod2(block, self._matchable)
                    if fired is None and self.fast:
                        # A float array: `fast` must not fall back to the lift (see
                        # `_decode_batch`), so its values go through `_residuals` first.
                        fired = _fired_mod2(_residuals(block, 2), self._matchable)
                    done = fired is not None and self._decode_batch(fired, out[begin:stop])
                if done:
                    self._timed(certified, began, block.shape[0], begin == 0 or block.shape[0] == size)
                    continue
            stop = min(stop, shots)
            for at in range(begin, stop, step):
                residuals = _residuals(detections[at:min(at + step, stop)], self.dimension)
                self._match_and_lift(residuals, out[at:min(at + step, stop)], self.matching_passes)
        return out

    def _decode_batch(self, fired: np.ndarray, out: np.ndarray) -> bool:
        """
        The predictions of `_match_and_lift` at q = 2 from one `decode_batch` call, when the
        decoder qualifies (`_batch_applies`).

        With more than 64 fault ids, PyMatching's decode_batch XORs the fault ids of the edges
        on the same shortest paths, between the same matched detection events, that
        `decode_to_edges_array` returns, on the same graph. With every edge weight positive
        after PyMatching rounds it, those edges are a forest whose odd-degree detectors are the
        fired ones. Peeling it at q = 2 then gives every edge power 1 and leaves no residual on
        a matchable detector, so the lift's prediction is the XOR of the edges' observables,
        which is what decode_batch returns, and the later passes have nothing to do.

        With `fast`, the edges carry only the observables as fault ids, so there are at most 64
        of them, and decode_batch reads the prediction off the 64-bit observable masks that it
        carries along while matching. The matching and its weight are the same, but between two
        matched detection events the masks may follow another path of the same weight than the
        one `decode_to_edges_array` returns. A prediction can then differ from the lift's only
        on a shot that has two or more corrections of minimum weight with different
        observables. With more than 64 observables, PyMatching reads the shortest paths as
        above, and `fast` changes nothing.

        A block that PyMatching refuses goes to the lift without `fast`, which gives the same
        predictions. With `fast` the lift could break a tie another way, and a shot's prediction
        would then depend on the other shots of its block. So with `fast` each shot of a
        refused block is decoded alone with `Matching.decode`, which reads the same 64-bit
        masks as decode_batch, and a shot PyMatching refuses predicts no shift, as in the lift.

        Args:
            fired: (shots, matching nodes) uint8 array from `_fired_mod2`, 1 where a matchable
                detector has an odd value.
            out: (shots, num_observables) int64 array of zeros, filled in place.

        Returns:
            bool: False, with `out` untouched, when PyMatching refused the block (a shot with odd
                parity in a component without a boundary) and `fast` is off. The caller then
                decodes the block shot by shot, which predicts no shift for such a shot.
        """
        no = self.num_observables
        try:
            predictions = self._matching.decode_batch(fired)
        except ValueError:
            if not self.fast:
                return False
            for s in np.flatnonzero(fired.any(axis=1)).tolist():
                try:
                    out[s] = self._matching.decode(fired[s])[:no]
                except ValueError:
                    pass
            return True
        out[:] = predictions[:, :no]
        return True

    def _certifies(self, remaining: int = 0, first: bool = False) -> bool:
        """
        Whether `decode_shots` decodes its next block with `_decode_certified` rather than
        `_decode_batch`. Both give the same predictions, so this only weighs their speed: not
        before its tables pay for themselves (`_worth_building`), then the certified decoding,
        unless the last blocks decoded each way found it slower. It is tried again every
        `_RETRY_BLOCKS` blocks, and `_decode_batch` is first timed after a block where
        `_decode_certified` decoded more than `_RETRY_FRACTION` of the shots again.

        Args:
            remaining: The shots of this `decode_shots` call from the next block on.
            first: Whether the next block is the first of its call.
        """
        if self.fast or not self._batch:
            return False
        if self._certified is None:
            if not self._worth_building(remaining, first):
                return False
            made = _masks_and_tables(self)
            if made:
                self._near = _match_tables(self, made[1])
            self._certified = made
        if self._certified is False:
            return False
        certified, exact, blocks = self._costs[:3]
        if certified is None or blocks % _RETRY_BLOCKS == 0:
            return True
        if exact is None:
            return self._certified[2] <= _RETRY_FRACTION
        return certified <= exact

    def _worth_building(self, remaining: int, first: bool) -> bool:
        """
        Whether to make `_decode_certified`'s tables before the next block, which costs about
        `_BUILD_SECONDS` once per process (loading the kernels) and `_BUILD_SECONDS_PER_EDGE`
        per edge, or with sdim's native kernels (`_native_tables`) `_NATIVE_BUILD_SECONDS` per
        decoder and `_NATIVE_BUILD_SECONDS_PER_EDGE` per edge, and saves some `_gain` of
        `_decode_batch`'s time per shot. They are made when
        the rest of this call saves that much, or, at the start of a call, when `_decode_batch`
        has already taken `_AMORTIZE` times as long and at least `_SHORT_RUN_SECONDS`. A first
        call so is never made slower by more than the estimate is off, and the cost is paid
        for many small calls, but not in a run whose decoding takes less than
        `_SHORT_RUN_SECONDS`, which the tables of a small decoder would make slower if it ended
        soon after them. The estimates are those of a slow shared machine; they change only
        when the tables are made.
        """
        if not jit_enabled() or self.num_observables > 64:
            self._certified = False
            return False
        costs = self._costs
        per_shot = costs[1]
        if _BUILD_SCALE == 0:
            return True
        if per_shot is None:
            return False

        def pays(cob: bool) -> bool:
            cost = self._build_cost(cob)
            return remaining * per_shot * _gain(cob) >= cost or (
                first and costs[5] >= max(_AMORTIZE * cost, _SHORT_RUN_SECONDS))

        if not pays(True):
            return False
        if costs[6] is None:
            self._build_lift()
            costs[6] = coboundary(self._num_nodes, self._edge_u, self._edge_v, self.edge_obs,
                                  self.num_observables, self._adj_start, self._adj_other, self._adj_edge)
        return pays(costs[6])

    def _build_cost(self, cob: bool) -> float:
        """`_worth_building`'s estimate of the seconds that making the tables takes."""
        if _native_tables():
            return _BUILD_SCALE * (_NATIVE_BUILD_SECONDS + len(self.edge_u) * _NATIVE_BUILD_SECONDS_PER_EDGE[cob])
        return _BUILD_SCALE * ((0 if _LOADED else _BUILD_SECONDS) + len(self.edge_u) * _BUILD_SECONDS_PER_EDGE[cob])

    def _block_shots(self, step: int, remaining: int) -> int:
        """
        The shots of `decode_shots`' next block for `_decode_batch`: `step`, or, with sdim's
        native kernels (`_native_tables`) while `_decode_batch`'s seconds per shot are unknown
        and the tables undecided, `step >> _PROBE_SHIFT` when at least `step` shots remain.
        The first of these probes prepares PyMatching's graph and is not timed; the second is
        taken only when the tables could pay for themselves in this call even at the seconds
        per shot of the first, which bound them from above. The call so learns, after a small
        block rather than a whole one, whether the tables pay in its own remaining shots (a
        fresh decoder's one call of 200,000 shots at repetition d = 3 is two blocks, which
        would otherwise both be decoded before it knows). A decoder gets at most two of them,
        also when PyMatching refuses them (they are then not timed). The predictions are the
        same for any blocks.

        Args:
            step: The shots of a whole block.
            remaining: The shots of this `decode_shots` call from the next block on.
        """
        costs = self._costs
        if (remaining < step or self._certified is not None or costs[1] is not None or costs[8] >= 2
                or self.fast or not self._batch or not _native_tables()):
            return step
        if costs[4]:
            bound = costs[7]
            if bound is None or remaining * bound * _gain(True) < self._build_cost(True):
                return step
        elif not math.isfinite(self._build_cost(True)):
            return step
        costs[8] += 1
        return max(1, step >> _PROBE_SHIFT)

    def _timed(self, certified: bool, began: float, shots: int, whole: bool = True) -> None:
        """
        Records the seconds per shot of a block that `_certifies` chose to decode as it did.
        The short last block of a call of more than one block (`whole` false) is mostly the
        fixed cost of a call (a call of 2^20 shots at repetition d = 5 ends with 16 shots, which
        took about 100 times as long a shot as its whole blocks), so it only adds to
        `_decode_batch`'s seconds in all; kept, it would make the next call choose the slower
        decoding until `_RETRY_BLOCKS` blocks later.
        """
        if not self._batch or self.fast or self._certified is False or shots == 0:
            return
        costs = self._costs
        if not certified:
            costs[5] += time.perf_counter() - began
        if not whole:
            return
        costs[2] += 1
        # The first block of each kind also prepares PyMatching's graph, so it is not timed; its
        # seconds per shot bound `_decode_batch`'s from above (`_block_shots`).
        if costs[3 + (not certified)]:
            costs[0 if certified else 1] = (time.perf_counter() - began) / shots
        elif not certified:
            costs[7] = (time.perf_counter() - began) / shots
        costs[3 + (not certified)] = True

    def _decode_certified(self, block: np.ndarray, buffer: np.ndarray, out: np.ndarray):
        """
        The predictions of `_decode_batch`, without PyMatching for the shots where sdim's native
        `decode_match` finds that every correction of least weight moves the same observables
        (without it, those whose matching `_certify.presolve` proves to be the only one of least
        weight), and read off PyMatching's
        64-bit observable masks for the shots that `_certify.certify` proves they equal on. The
        other shots are decoded again by `_decode_batch`'s graph.

        The graph with only the observables as fault ids finds the same matchings, and refuses
        the same shots, as `_decode_batch`'s graph (the fault ids do not change the matching),
        and both kernels leave every shot that could be refused to it: a block with such a shot
        returns False, as there.

        Args:
            block: (shots, num_detectors) array of detector values. A C-contiguous array of
                1-byte integers or booleans with a multiple of 8 detectors is read in place,
                as 64-bit words, and any other one is copied byte for byte (only bit 0 of each
                byte is read: x mod 2); any other integer or boolean array goes through
                `_fired_mod2`.
            buffer: (bytes, packed) uint64 scratch arrays of >= shots rows: ceil(matching nodes
                / 8) words, and ceil(that / 8) words for the bit-packed syndromes.
            out: As for `_decode_batch`.

        Returns:
            True when `out` is set, False when PyMatching refused the block (`out` is then
            untouched), and None when `block` is neither an integer nor a boolean array.
        """
        masks, found, _, stats, keep = self._certified
        n, scale, head, wide, shift, ball_ptr, ball_node, ball_dist, radius, cycle, p, to_boundary, ties = found
        no = self.num_observables
        shots = block.shape[0]
        width = keep.shape[0]
        raw, packed = buffer
        packed = packed[:shots]
        if not (isinstance(block, np.ndarray) and block.ndim == 2):
            return None
        if (block.dtype.itemsize == 1 and block.dtype.kind in "biu" and block.flags.c_contiguous
                and block.shape[1] % 8 == 0 and block.shape[1] >= 8 * width):
            src = block.view(np.uint64)
        elif block.dtype.itemsize == 1 and block.dtype.kind in "biu":
            # Bit 0 of each byte is x mod 2 for 1-byte integers and booleans; the bytes past the
            # last node are left as they are, and `keep` clears them.
            src = raw[:shots]
            cols = min(block.shape[1], 8 * width)
            np.copyto(src.view(np.uint8)[:, :cols], block[:, :cols], casting="unsafe")
        else:
            fired = _fired_mod2(block, self._matchable, padded=True)
            if fired is None:
                return None
            src = fired.base.view(np.uint64)
        predicted = np.zeros((shots, no), dtype=np.int64)
        rest = np.empty(shots, dtype=np.int64)
        match, native = _native_match(), _native_presolve()
        if match is not None and self._near is not None:
            left = match(self._near, np.ascontiguousarray(src), keep, packed, predicted, rest, _NO_WEIGHTS)
        elif native is not None:
            left = native(src, keep, packed, wide, shift, ball_ptr, ball_node, ball_dist, radius, int(cycle),
                          p, to_boundary, predicted, rest, stats)
        else:
            left = presolve(src, keep, packed, head, wide, shift, ball_ptr, ball_node, ball_dist, radius, cycle,
                            p, to_boundary, predicted, rest, stats)
        again = 0
        if left:
            # The same detection events, in the same order, as the uint8 syndromes would give.
            matched = packed[:left].view(np.uint8)[:, :width]
            try:
                predictions, weights = masks.decode_batch(matched, return_weights=True, bit_packed_shots=True)
            except ValueError:
                return False
            native_certify = _native_certify()
            if native_certify is not None and weights.dtype == np.float64:
                ok = native_certify(packed[:left], n, weights, scale, head, wide, shift, ball_ptr, ball_node,
                                    ball_dist, radius, int(cycle), ties)
            else:
                ok = certify(packed[:left], n, weights, scale, head, wide, shift,
                             ball_ptr, ball_node, ball_dist, radius, cycle, ties)
            redo = np.flatnonzero(~ok)
            again = redo.size
            if again:
                predictions[redo] = self._matching.decode_batch(matched[redo], bit_packed_shots=True)[:, :no]
            predicted[rest[:left]] = predictions[:, :no]
        self._certified[2] = again / max(1, shots)
        out[:] = predicted
        return True

    def decode_shots_with_lines(self, detections: np.ndarray) -> tuple:
        """
        The predictions of `decode_shots`, with the lines of the compiled model behind them.

        Every pass peels each matched edge e of a shot with a power a, and the prediction is the
        sum of a * e[observables]. Each edge is a line of the model the decoder was compiled on
        (`edges.edge_sources`), and this method names it with its power on that line's
        generator. Over the entries of a shot, the sum of power * generator is the correction:
        its observable part is the prediction, and its detector part is the syndrome less the
        residual the passes leave. `sdim.magic.ExactCorrector.read_lines` reads such lines, of
        the model `ExactCorrector.lines`, as a hypothesis.
        The edges' lines are read from the compiled model on the first call (one pass over
        its mechanisms), so that model must not change between compiling and that call.

        The passes are those of `decode_shots`, and the kernel writes each peeled edge out as
        well, at O(1) per edge, so the predictions are equal. This method matches shot by shot
        even with `fast` set, so it then predicts what `decode_shots` predicts without `fast`,
        which differs from the fast predictions only on shots with two or more corrections of
        minimum weight (see `_decode_batch`).

        Args:
            detections: As for `decode_shots`.

        Returns:
            tuple: (predictions, shot_ptr, line, power). predictions is what `decode_shots`
                returns. Shot r has the entries shot_ptr[r]:shot_ptr[r + 1] of line and power
                (int64), pass by pass in the order of peeling, one per peeled edge with a
                non-zero power. An edge peeled in two passes appears twice. line is an index
                into the compiled model's `mechanisms`, and power is in [1, dimension). An edge
                without a source line (a line that only a mechanism of rank 2 or more holds)
                has line -1 and power 0.

        Raises:
            KeyError, ValueError: As for `decode_shots`, and ValueError when the decoder was not
                compiled by `compile_decoder_for_dem`, so it does not know its lines.
        """
        self._find_edge_lines()
        if self.edge_line is None:
            raise ValueError("this decoder does not know the lines behind its edges: compile it with "
                             "compile_decoder_for_dem")
        _check_shape(detections, self.num_detectors)
        shots = detections.shape[0]
        out = np.zeros((shots, self.num_observables), dtype=np.int64)
        records = [np.zeros((0, 3), dtype=np.int64)]
        if self._num_nodes and self.num_observables:
            step = max(1, _BLOCK_ENTRIES // max(1, detections.shape[1]))
            for start in range(0, shots, step):
                block = detections[start:start + step]
                residuals = _residuals(block, self.dimension)
                peeled = []
                self._match_and_lift(residuals, out[start:start + step], self.matching_passes, peeled)
                for rec in peeled:
                    rec[:, 0] += start
                records.extend(peeled)
        record = np.concatenate(records)
        record = record[np.argsort(record[:, 0], kind="stable")]
        ptr = np.zeros(shots + 1, dtype=np.int64)
        np.cumsum(np.bincount(record[:, 0], minlength=shots), out=ptr[1:])
        edge = record[:, 1]
        line = np.asarray(self.edge_line, dtype=np.int64)[edge]
        power = record[:, 2] % self.dimension * np.asarray(self.edge_line_scale, dtype=np.int64)[edge]
        return out, ptr, line, power % self.dimension

    def _match_and_lift(self, residuals: np.ndarray, out: np.ndarray, passes: int,
                        record: list | None = None) -> None:
        """
        Runs `passes` matching passes over all shots, one pass at a time.

        In each pass, PyMatching matches the fired detectors of every shot that is still active,
        one call per distinct set of events (see `_edges_call`), and one kernel call then peels all of the
        pass's matchings. A shot stops when no matchable detector has a residual left, or when
        PyMatching raises ValueError for it (odd parity in a component without a boundary, see
        the module docstring). Each shot goes through the same steps, in the same order, as it
        would on its own.

        Args:
            residuals: (shots, num_detectors) C-contiguous int64 array of values mod q. Updated
                in place: each pass subtracts what its matched edges explain.
            out: (shots, num_observables) int64 array of predictions mod q, updated in place.
            passes: The number of passes to run (at least 1).
            record: Optional list. Each pass appends to it a (peeled edges, 3) int64 array of
                rows (row of `residuals`, edge, power), one per edge peeled with a non-zero power.

        Raises:
            KeyError: PyMatching matched a pair of nodes that no edge joins.
            ValueError: an edge coefficient has no inverse mod q (q is not prime).
        """
        decode = _edges_call(self._matching)
        active = np.arange(residuals.shape[0], dtype=np.int64)
        for _ in range(passes):
            # PyMatching is deterministic, so each distinct set of events is decoded once and
            # its edges are reused for every row that has it.
            active, ptr, events, rep = _distinct_events(residuals, active, self._matchable)
            if len(active) == 0:
                return
            found = []
            failed = []
            for i, r in enumerate(rep.tolist()):
                if r != i:
                    found.append(found[r])
                    if found[r] is _NO_PAIRS:
                        failed.append(i)
                    continue
                try:
                    found.append(decode(events[ptr[i]:ptr[i + 1]]))
                except ValueError:
                    found.append(_NO_PAIRS)
                    failed.append(i)
            starts = np.zeros(len(found) + 1, dtype=np.int64)
            np.cumsum(np.fromiter(map(len, found), dtype=np.int64, count=len(found)),
                      out=starts[1:])
            pairs = np.concatenate(found)
            extra = ()
            if record is not None:
                # A pass peels each matched pair once at most, so a row per pair is room enough.
                extra = (np.zeros((len(pairs), 3), dtype=np.int64), np.zeros(1, dtype=np.int64))
            status, x, y = _lift_pass(
                residuals, out, active, pairs, starts, self._adj_start,
                self._adj_other, self._adj_edge, self._edge_u, self._edge_v, self._coef_u,
                self._coef_v, self._inv_u, self._inv_v, self._obs, self.dimension, *extra)
            if extra:
                record.append(extra[0][:extra[1][0]])
            if status == _NO_EDGE:
                raise KeyError(self._key(int(x), int(y)))
            if status == _NOT_INVERTIBLE:
                raise ValueError(f"the coefficient of edge {x} at detector {y} has no inverse "
                                 f"mod {self.dimension}")
            if failed:
                active = np.delete(active, failed)


def _check_shape(detections: np.ndarray, num_detectors: int) -> None:
    """Raises ValueError unless `detections` is a (shots, num_detectors) array."""
    shape = np.shape(detections)
    if len(shape) != 2 or shape[1] != num_detectors:
        raise ValueError(f"detections must have shape (shots, {num_detectors}), not {shape}")


def _residuals(block, d: int) -> np.ndarray:
    """
    `np.asarray(block, dtype=np.int64) % d` as a new C-contiguous array, the same values.

    A sampler returns values in [0, q) already, so for an integer or boolean array the mod, one
    division per entry, runs only when some value is outside [0, q). A boolean or unsigned array
    of at most 32 bits converts to int64 exactly, so its own max tells, which reads a quarter of
    the bytes of the copy or less. Other integer arrays are checked by a min and a max over the
    copy. Anything else (a list, a float array) goes through the expression itself.
    """
    if not (isinstance(block, np.ndarray) and block.dtype.kind in "biu"):
        return np.ascontiguousarray(np.asarray(block, dtype=np.int64) % d)
    exact = block.dtype.kind == "b" or (block.dtype.kind == "u" and block.dtype.itemsize <= 4)
    reduce = exact and block.size > 0 and int(block.max()) >= d
    residuals = np.array(block, dtype=np.int64, order="C")
    if not exact:
        reduce = residuals.size > 0 and (residuals.min() < 0 or residuals.max() >= d)
    if reduce:
        np.remainder(residuals, d, out=residuals)
    return residuals


def _fired_mod2(block, matchable: np.ndarray, padded: bool = False) -> np.ndarray | None:
    """
    The binarized syndromes of a block at q = 2, read from the caller's array without an int64
    copy, or None when `block` is not an integer or boolean array (the caller then takes the
    path through `_residuals`).

    For an integer x of any width and sign, x mod 2 is x & 1 (two's complement), so the result
    equals what `_fired_rows` gives on `_residuals(block, 2)`, with a row of zeros for each shot
    that has no fired matchable detector.

    Args:
        block: (shots, num_detectors) array of detector values.
        matchable: (matching nodes,) bool, True for the detectors that have an edge.
        padded: Whether to write the result into the first columns of a C-contiguous array of
            zeros with a multiple of 8 columns (its `base`), as `_decode_certified` reads it.

    Returns:
        (shots, matching nodes) uint8 array, or None.
    """
    if not (isinstance(block, np.ndarray) and block.dtype.kind in "biu"):
        return None
    nodes = matchable.shape[0]
    head = block[:, :nodes]
    if padded:
        fired = np.zeros((block.shape[0], -(-nodes // 8) * 8), dtype=np.uint8)[:, :nodes]
        if block.dtype.kind == "b":
            fired[...] = head
        else:
            np.bitwise_and(head, 1, out=fired, casting="unsafe")
    elif block.dtype.kind == "b":
        fired = head.astype(np.uint8)
    else:
        fired = np.bitwise_and(head, 1).astype(np.uint8, copy=False)   # a new array
    if not matchable.all():
        fired[:, ~matchable] = 0
    return fired


def _batch_applies(decoder: CompiledMatchingDecoder) -> bool:
    """
    Whether `decode_shots` may decode with one `decode_batch` call (`_decode_batch`): q = 2,
    observables to predict, every edge coefficient odd (invertible mod 2), and every edge weight
    at least 1 after PyMatching scales the weights before rounding them to integers (by 1 when
    they are all integers, else by (2**24 - 1) / the largest weight), so that no edge rounds to
    weight 0.
    """
    if decoder.dimension != 2 or decoder.num_observables == 0 or len(decoder.edge_u) == 0:
        return False
    arrays = (decoder.edge_cu, decoder.edge_v, decoder.edge_cv, decoder.edge_weight)
    if (jit_enabled() and all(type(a) is np.ndarray and a.ndim == 1 for a in arrays)
            and arrays[0].dtype == arrays[1].dtype == arrays[2].dtype == np.int64
            and arrays[3].dtype == np.float64 and len({a.shape[0] for a in arrays}) == 1):
        return bool(_batch_edges(*arrays))     # the same test in one pass
    inner = np.asarray(decoder.edge_v) >= 0
    if not (np.all(np.asarray(decoder.edge_cu) % 2 == 1)
            and np.all(np.asarray(decoder.edge_cv)[inner] % 2 == 1)):
        return False
    w = np.asarray(decoder.edge_weight, dtype=np.float64)
    if not np.all(np.isfinite(w)) or w.min() <= 0:
        return False
    scale = 1.0 if np.all(w == np.round(w)) else (2 ** 24 - 1) / w.max()
    return bool(w.min() * scale >= 1)


@_kernel
def _batch_edges(cu, v, cv, w):
    """The edge test of `_batch_applies` on int64 coefficients and float64 weights of one length."""
    for k in range(cu.shape[0]):
        if cu[k] % 2 != 1 or (v[k] >= 0 and cv[k] % 2 != 1):
            return False
    lo = np.inf
    hi = -np.inf
    integral = True
    for k in range(w.shape[0]):
        x = w[k]
        if not np.isfinite(x):
            return False
        lo = min(lo, x)
        hi = max(hi, x)
        if integral and math.floor(x) != x:
            integral = False
    if lo <= 0:
        return False
    scale = 1.0 if integral else (2 ** 24 - 1) / hi
    return lo * scale >= 1


def _masks_and_tables(decoder: CompiledMatchingDecoder):
    """
    What `_decode_certified` needs: [the graph of `_matching_graph` with the observables as its
    only fault ids, `certify`'s tables, the fraction of shots the last block decoded again,
    `presolve`'s counts, the uint64 words of bytes that are 1 at the matchable nodes], or
    False when it cannot certify anything (more than 64 observables, observables that are not
    a coboundary with a negative weight, an edge heavier than _MAX_EDGE_WEIGHT, which PyMatching
    leaves out of its graph, or numba's JIT switched off, which would make `certify` slower than
    decoding).
    """
    if not jit_enabled() or decoder.num_observables > 64:
        return False
    if not bool(np.all(np.abs(decoder.edge_weight) <= _MAX_EDGE_WEIGHT)):
        return False
    found = tables(decoder._num_nodes, decoder._edge_u, decoder._edge_v, decoder.edge_weight,
                   decoder.edge_obs, decoder.num_observables, decoder._adj_start, decoder._adj_other,
                   decoder._adj_edge)
    if found is None:
        return False
    # Loads the kernel now, so that the first block's time is the decoding's alone.
    if _native_certify() is None:
        certify(np.zeros((0, 1), dtype=np.uint64), found[0], np.zeros(0), *found[1:10], found[12])
    width = -(-decoder._num_nodes // 8)
    keep = np.zeros(8 * width, dtype=np.uint8)
    keep[:decoder._num_nodes] = decoder._matchable
    keep = keep.view(np.uint64)
    empty = np.zeros((0, width), dtype=np.uint64)
    if _native_presolve() is None:
        presolve(empty, keep, empty, *found[2:12],
                 np.zeros((0, decoder.num_observables), dtype=np.int64), np.zeros(0, dtype=np.int64),
                 np.zeros((1, 3), dtype=np.int64))
    stats = np.zeros((_MAX_PRESOLVED // _BUCKET + 1, 3), dtype=np.int64)
    global _LOADED
    _LOADED = True
    return [_masks_graph(decoder), found, 0.0, stats, keep]


def _masks_graph(decoder: CompiledMatchingDecoder) -> pymatching.Matching:
    """
    `_matching_graph(decoder, masks=True)`, from the matrices of sdim._native's `graph_columns`
    where that call gives them for the decoder's edges with its batch flag (the matrices of
    `_check_columns`, as `_build_native` makes the decoder's own graph), else from
    `_matching_graph`. With the native module the certified tables so load no numba kernel:
    loading `_check_columns` takes some 60 ms of a process's first build.
    """
    found = decoder._native_columns()
    if found is None or found[0] != decoder._batch:
        return _matching_graph(decoder, masks=True)
    matching = _native_columns_graph(found, decoder.edge_weight)
    if decoder._batch:
        matching.ensure_num_fault_ids(decoder.num_observables)
    return matching


def _native_columns_graph(found, w: np.ndarray) -> pymatching.Matching:
    """The graph of `_graph_from_columns` from the matrices `graph_columns` gave (`found`)."""
    _, ones, indices, indptr, nodes, ids, fptr, rows, _ = found
    m = w.shape[0]
    check = _csc(ones[:indices.shape[0]], indices, indptr, (nodes, m))
    faults = _csc(ones[:ids.shape[0]], ids, fptr, (rows, m))
    return _load_columns(check, faults, w)


def _matching_graph(decoder: CompiledMatchingDecoder, masks: bool = False) -> pymatching.Matching:
    """
    The PyMatching graph of the decoder's edges, in edge order, with "disallow" for a second
    edge on the same pair. When the decoder qualifies for `_decode_batch`, each edge carries its
    observables as fault ids (fault ids do not change the matching or the edges it returns) and
    the graph has at least `_BATCH_MIN_FAULT_IDS` of them, or exactly `num_observables` with
    `fast` or `masks` (the graph `_decode_certified` reads the masks of).

    The graph is built in one call from a check matrix where that gives the graph
    `_graph_edge_by_edge` builds and there are enough edges to pay for the matrices: made in
    numba by `_graph_from_columns` (some 17 us, the time of some 36 `add_edge` calls), else with
    numpy by `_graph_from_check_matrix` (about 20 us), and edge by edge otherwise.
    """
    matching = None
    if len(decoder.edge_u) >= _COLUMNS_MIN_EDGES:
        matching = _graph_from_columns(decoder, decoder._batch)
    if matching is None:
        fault_ids = None
        if decoder._batch:
            m = len(decoder.edge_u)
            fault_ids = np.nonzero(np.asarray(decoder.edge_obs, dtype=np.int64).reshape(m, -1) % 2)
        if len(decoder.edge_u) >= _CHECK_MATRIX_MIN_EDGES:
            matching = _graph_from_check_matrix(decoder, fault_ids)
    if matching is None:
        matching = _graph_edge_by_edge(decoder, fault_ids)
    if decoder._batch:
        no = decoder.num_observables
        matching.ensure_num_fault_ids(no if decoder.fast or masks else max(no, _BATCH_MIN_FAULT_IDS))
    return matching


def _graph_edge_by_edge(decoder: CompiledMatchingDecoder, fault_ids) -> pymatching.Matching:
    """
    The graph of `_matching_graph`, one `add_edge` or `add_boundary_edge` call per edge.

    Args:
        decoder: The decoder whose edges to add (edge_u, edge_v, edge_weight).
        fault_ids: None, or (edges, ids) as `np.nonzero` gives them: edge edges[i] carries
            fault id ids[i]. Most edges carry none and get None.
    """
    matching = pymatching.Matching()
    obs_ids = [None] * len(decoder.edge_u)
    if fault_ids is not None:
        for k, o in zip(fault_ids[0].tolist(), fault_ids[1].tolist()):
            if obs_ids[k] is None:
                obs_ids[k] = {o}
            else:
                obs_ids[k].add(o)
    # Matching.add_edge and add_boundary_edge only turn fault_ids=None into an empty set and
    # error_probability=None into -1 before they call the graph's own method, which is called
    # here directly. Each call copies its set of fault ids, so the edges without any share one.
    graph = matching._matching_graph
    add_edge, add_boundary_edge = graph.add_edge, graph.add_boundary_edge
    none = set()
    for u, v, w, f in zip(decoder.edge_u.tolist(), decoder.edge_v.tolist(),
                          decoder.edge_weight.tolist(), obs_ids):
        if v < 0:
            add_boundary_edge(u, none if f is None else f, w, -1.0, "disallow")
        else:
            add_edge(u, v, none if f is None else f, w, -1.0, "disallow")
    return matching


def _graph_from_check_matrix(decoder: CompiledMatchingDecoder, fault_ids) -> pymatching.Matching | None:
    """
    The graph of `_graph_edge_by_edge` from one `Matching.load_from_check_matrix` call, or None
    where that call would not build the same graph.

    PyMatching's loader adds column c of the check matrix with the same C++ call that
    `add_edge` (two rows: node1, node2 in the column's stored order) or `add_boundary_edge`
    (one row, with `use_virtual_boundary_node=True`) makes, with column c of the faults matrix
    as fault ids, weight `weights[c]` and no error probability, column by column. It starts from
    as many nodes and fault ids as the matrices have rows, which here are the largest node and
    fault id plus one, the sizes that adding the edges one by one ends with. So the edges, their
    order and each node's list of neighbours are those of `_graph_edge_by_edge`.

    The loader differs from `add_edge` where it adds an edge whose weight is above PyMatching's
    largest (2**24 - 1 in absolute value; `add_edge` warns and leaves it out) and on a negative
    node, a self-loop or a node or weight that is not a plain integer or float, so such a decoder
    (only a hand-built one) returns None. So does one without edges.

    Args:
        decoder: As for `_graph_edge_by_edge`.
        fault_ids: As for `_graph_edge_by_edge`.
    """
    u = np.asarray(decoder.edge_u)
    v = np.asarray(decoder.edge_v)
    w = np.asarray(decoder.edge_weight)
    m = u.shape[0] if u.ndim == 1 else 0
    if m == 0 or v.shape != u.shape or w.shape != u.shape:
        return None
    if any(a.dtype.kind not in "iu" or (a.dtype.kind == "u" and a.dtype.itemsize >= 8) for a in (u, v)):
        return None
    if w.dtype.kind not in "iuf":
        return None
    u = u.astype(np.int64)
    v = v.astype(np.int64)
    w = w.astype(np.float64)
    if int(u.min()) < 0 or bool(np.any(u == v)) or not bool(np.all(np.abs(w) <= _MAX_EDGE_WEIGHT)):
        return None
    inner = v >= 0
    indptr = np.zeros(m + 1, dtype=np.int64)
    np.cumsum(1 + inner, out=indptr[1:])
    indices = np.empty(int(indptr[-1]), dtype=np.int64)
    indices[indptr[:-1]] = u
    indices[indptr[:-1][inner] + 1] = v[inner]
    nodes = int(max(int(u.max()), int(v.max()))) + 1
    check = _csc(np.ones(indices.shape[0], dtype=np.uint8), indices, indptr, (nodes, m))
    if fault_ids is None or len(fault_ids[0]) == 0:
        faults = _csc(np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.int64), np.zeros(m + 1, dtype=np.int64),
                      (0, m))
    else:
        edges, ids = (np.asarray(a, dtype=np.int64) for a in fault_ids)
        fptr = np.zeros(m + 1, dtype=np.int64)
        np.cumsum(np.bincount(edges, minlength=m), out=fptr[1:])
        # np.nonzero lists the ids edge by edge and in increasing order within an edge, the order
        # in which `add_edge` stores a set of them.
        faults = _csc(np.ones(ids.shape[0], dtype=np.uint8), ids, fptr, (int(ids.max()) + 1, m))
    return _load_columns(check, faults, w)


def _graph_from_columns(decoder: CompiledMatchingDecoder, faulted: bool) -> pymatching.Matching | None:
    """
    The graph of `_graph_from_check_matrix`, with the fault ids `_matching_graph` gives it when
    `faulted`, its matrices made in one numba pass (`_check_columns`); or None where the edges
    are not 1-D int64 nodes, float64 weights and (for `faulted`) int64 observables of one length,
    or numba's JIT is off: `_graph_from_check_matrix` then decides.
    """
    if not jit_enabled():
        return None
    u, v, w = decoder.edge_u, decoder.edge_v, decoder.edge_weight
    obs = decoder.edge_obs if faulted else _NO_OBS
    if not (type(u) is type(v) is type(w) is type(obs) is np.ndarray and u.ndim == v.ndim == w.ndim == 1
            and u.dtype == v.dtype == obs.dtype == np.int64 and w.dtype == np.float64):
        return None
    m = u.shape[0]
    if m == 0 or v.shape[0] != m or w.shape[0] != m:
        return None
    if faulted:
        no = decoder.num_observables
        if type(no) is not int or no < 1 or obs.size != m * no or obs.shape[0] != m:
            return None
        obs = obs.reshape(m, no)
    ok, indices, indptr, nodes, ids, fptr, rows = _check_columns(u, v, w, obs, _MAX_EDGE_WEIGHT)
    if not ok:
        return None
    check = _csc(np.ones(indices.shape[0], dtype=np.uint8), indices, indptr, (nodes, m))
    faults = _csc(np.ones(ids.shape[0], dtype=np.uint8), ids, fptr, (rows, m))
    return _load_columns(check, faults, w)


_NO_OBS = np.zeros((0, 0), dtype=np.int64)


@_kernel
def _check_columns(u, v, w, obs, max_weight):
    """
    The arrays `_graph_from_check_matrix` makes: the check matrix's indices, indptr and number
    of rows, and those of the faults matrix (the odd observables of each edge, by row of `obs`;
    none for a 0 x 0 `obs`), with ok False where it would return None.
    """
    m = u.shape[0]
    indptr = np.empty(m + 1, dtype=np.int64)
    fptr = np.zeros(m + 1, dtype=np.int64)
    indptr[0] = 0
    nodes = 0
    rows = 0
    faulted = obs.shape[0] == m
    for k in range(m):
        a = u[k]
        b = v[k]
        if a < 0 or a == b or not abs(w[k]) <= max_weight:
            return False, indptr[:0], indptr, 0, fptr[:0], fptr, 0
        indptr[k + 1] = indptr[k] + (2 if b >= 0 else 1)
        nodes = max(nodes, a + 1, b + 1)
        fptr[k + 1] = fptr[k]
        if faulted:
            for o in range(obs.shape[1]):
                if obs[k, o] % 2 != 0:
                    fptr[k + 1] += 1
                    rows = max(rows, o + 1)
    indices = np.empty(indptr[m], dtype=np.int64)
    ids = np.empty(fptr[m], dtype=np.int64)
    for k in range(m):
        indices[indptr[k]] = u[k]
        if v[k] >= 0:
            indices[indptr[k] + 1] = v[k]
        j = fptr[k]
        if faulted:
            for o in range(obs.shape[1]):
                if obs[k, o] % 2 != 0:
                    ids[j] = o
                    j += 1
    return True, indices, indptr, nodes, ids, fptr, rows


def _load_columns(check, faults, w) -> pymatching.Matching:
    """The graph of PyMatching's check-matrix loader on these matrices and weights."""
    m = w.shape[0]
    global _LOADER
    if _LOADER is None:
        _LOADER = getattr(_cpp_pymatching(), "sparse_column_check_matrix_to_matching_graph", False)
    loader = _LOADER
    if not loader:
        matching = pymatching.Matching()
        matching.load_from_check_matrix(check, weights=w, faults_matrix=faults, merge_strategy="disallow",
                                        use_virtual_boundary_node=True)
    else:
        # What load_from_check_matrix does for these arguments: its other steps (converting the
        # matrices to csc_matrix, dropping stored zeros, error probabilities of -1, no
        # repetitions) change nothing here. Matching() would make an empty graph only to drop it:
        # its __init__ sets nothing but the graph.
        matching = pymatching.Matching.__new__(pymatching.Matching)
        matching._matching_graph = loader(check, w, _no_probabilities(m), "disallow", True, 1, None, None, faults)
    return matching


# PyMatching's C++ check-matrix loader, False where it has none, None until looked up;
# scipy.sparse.csc_matrix, None until imported.
_LOADER = None
_CSC_MATRIX = None


def _no_probabilities(m: int) -> np.ndarray:
    """m error probabilities of -1 (none), a read-only view of one shared array."""
    global _NO_PROBABILITIES
    shared = _NO_PROBABILITIES      # read once: another thread may replace it meanwhile
    if shared.shape[0] < m:
        shared = np.full(max(m, 2 * shared.shape[0]), -1.0)
        shared.flags.writeable = False
        _NO_PROBABILITIES = shared
    return shared[:m]


_NO_PROBABILITIES = np.full(0, -1.0)


def _sdim_native():
    """sdim's native module, or None (none built, or SDIM_NO_NATIVE set)."""
    from sdim._backend import _native

    return _native()


def _gain(cob: bool) -> float:
    """The share of `_decode_batch`'s time that `_decode_certified` is taken to save (`_worth_building`)."""
    return (_GAIN if _native_match() is None else _MATCH_GAIN)[cob]


def _native_match():
    """
    `decode_match` in sdim's native module (native/src/decode_match.cpp), or None. It solves a
    shot's matching exactly and predicts it when every correction of minimum weight, in
    PyMatching's integers, moves the same observables. It takes the place of `presolve`, which
    proves fewer shots.
    """
    return getattr(_sdim_native(), "decode_match", None)


def _match_tables(decoder: CompiledMatchingDecoder, found: tuple):
    """The tables of `decode_match` from `_certify.tables`' `found`, or None without sdim's native kernels."""
    make = getattr(_sdim_native(), "match_tables", None)
    if make is None:
        return None
    n, _, _, wide, _, ball_ptr, ball_node, ball_dist, radius, cycle, p, to_boundary, _ = found
    made = make(n, wide, ball_ptr, ball_node, ball_dist, radius, int(cycle), p, to_boundary,
                integer_weights(decoder.edge_weight)[0],
                _masks(decoder.edge_obs, len(decoder._edge_u), decoder.num_observables),
                decoder._adj_start, decoder._adj_other, decoder._adj_edge)
    return made if made.usable else None


def _native_presolve():
    """
    `_certify.presolve` in sdim's native module (`decode_presolve`, which takes the same
    arguments but `head` and gives the same results), or None: no native module, or one built
    before it had the kernel.
    """
    return getattr(_sdim_native(), "decode_presolve", None)


def _native_certify():
    """
    `_certify.certify` in sdim's native module (`decode_certify`, which takes the same arguments
    with an int `cycle` and float64 weights and gives the same results), or None.
    """
    return getattr(_sdim_native(), "decode_certify", None)


def _native_inverses():
    """`_inverses` in sdim's native module (`decode_inverses`, for q >= 1), or None."""
    return getattr(_sdim_native(), "decode_inverses", None)


def _native_lift():
    """`_build_lift`'s NumPy steps in sdim's native module (`decode_lift`, for q >= 1), or None."""
    return getattr(_sdim_native(), "decode_lift", None)


def _native_tables() -> bool:
    """
    Whether sdim's native module makes and reads the certified tables (no numba kernel to
    load): it has `tables`, `coboundary`, `certify`, `presolve`, `_inverses` and the columns of
    the graph with the observables as fault ids.
    """
    native = _sdim_native()
    return native is not None and all(
        hasattr(native, name) for name in ("decode_tables", "decode_coboundary", "decode_certify",
                                           "decode_presolve", "decode_inverses", "graph_columns"))


def _cpp_pymatching():
    """PyMatching's C++ module, or None."""
    try:
        from pymatching import _cpp_pymatching
    except ImportError:
        return None
    return _cpp_pymatching


def _csc(data, indices, indptr, shape):
    """
    The scipy.sparse.csc_matrix with these arrays (data all ones), made without scipy's checks
    and copies where scipy allows it: PyMatching's loader reads only its data, indices, indptr
    and shape. The arrays are made by `_graph_from_check_matrix`, and valid.
    """
    global _CSC_MATRIX
    if _CSC_MATRIX is None:
        from scipy.sparse import csc_matrix

        _CSC_MATRIX = csc_matrix
    csc_matrix = _CSC_MATRIX
    matrix = csc_matrix.__new__(csc_matrix)
    try:
        matrix.data, matrix.indices, matrix.indptr, matrix._shape = data, indices, indptr, shape
        if matrix.shape == shape and matrix.data is data and matrix.indices is indices and matrix.indptr is indptr:
            return matrix
    except Exception:
        pass
    return csc_matrix((data, indices, indptr), shape=shape)


# The fewest edges for which `_matching_graph` builds from a check matrix, made in numba
# (`_graph_from_columns`) or with numpy (`_graph_from_check_matrix`).
_COLUMNS_MIN_EDGES = 36
_CHECK_MATRIX_MIN_EDGES = 40

# PyMatching's largest edge weight in absolute value: `add_edge` leaves out an edge above it.
_MAX_EDGE_WEIGHT = 2 ** 24 - 1

# With more than 64 fault ids, PyMatching's decode_batch reads observables off the shortest paths
# that decode_to_edges_array returns (not off its 64-bit masks, which may take another path of
# equal weight). The `fast` setting gives it only the observables.
_BATCH_MIN_FAULT_IDS = 65

# The lift's arrays, which `_build_lift` makes on first use.
_LIFT = ("_adj_start", "_adj_other", "_adj_edge", "_edge_u", "_edge_v", "_coef_u", "_coef_v", "_inv_u",
         "_inv_v", "_obs")

# Derived attributes: _build makes them (the lift's on first use), and pickles leave them out.
_DERIVED = ("_batch", "_matching", "_certified", "_near", "_costs", "_num_nodes", "_matchable") + _LIFT

# `_certifies` tries `_decode_certified` again every this many blocks, and `_decode_batch` after a
# block where `_decode_certified` decoded more than this fraction of the shots again.
_RETRY_BLOCKS = 32
_RETRY_FRACTION = 0.02

# `_decode_certified` takes blocks this many times as large as the others.
_CERTIFIED_BLOCK = 4

# `_worth_building`'s estimates, indexed by whether the observables are a coboundary: the
# seconds to load the kernels, then per edge to make the tables (`_odd_cycle` makes the others
# dearer), and the share of `_decode_batch`'s time the certified decoding saves. Tests set
# _BUILD_SCALE to 0 to make the tables at once; _LOADED is set once a process has made them.
_BUILD_SECONDS = 0.06
_BUILD_SECONDS_PER_EDGE = (1.4e-5, 2.5e-6)
# The same with sdim's native kernels, which load nothing: per decoder, then per edge (some
# twice what a Perlmutter node takes).
_NATIVE_BUILD_SECONDS = 5e-4
_NATIVE_BUILD_SECONDS_PER_EDGE = (1.2e-5, 2e-6)
_GAIN = (0.12, 0.25)
# The same share with `decode_match`: 0.6 to 0.8 on the circuits of benchmarks/bench_decoder_stages.py.
_MATCH_GAIN = (0.5, 0.5)
_AMORTIZE = 3
# Many small calls make the tables only once `_decode_batch` has taken this long in all.
_SHORT_RUN_SECONDS = 0.05
# `_block_shots`' probes are blocks this many times smaller than a whole one.
_PROBE_SHIFT = 4
_BUILD_SCALE = 1.0
_LOADED = False

# decode_shots works on blocks of about this many (shot, detector) entries.
_BLOCK_ENTRIES = 1 << 20

_NO_PAIRS = np.zeros((0, 2), dtype=np.int64)
_NO_WEIGHTS = np.zeros(0, dtype=np.int64)

# Status codes of _lift_pass.
_OK, _NO_EDGE, _NOT_INVERTIBLE = 0, 1, 2


def _inverses_of(values, d):
    """`_inverses`, in sdim's native module when it has it and q is an int from 1 to 2**63 - 1."""
    native = _native_inverses()
    if (native is not None and type(d) is int and 0 < d < 1 << 63 and isinstance(values, np.ndarray)
            and values.dtype == np.int64 and values.ndim == 1 and values.flags.c_contiguous):
        return native(values, d)
    return _inverses(values, d)


@_kernel
def _inverses(values, d):
    """
    The inverse of each value mod q.

    Args:
        values: int64 array of residues mod q.
        d: The dimension.

    Returns:
        int64 array: values[i] ** -1 mod q by extended Euclid, or 0 if gcd(values[i], q) != 1.
    """
    out = np.empty(values.shape[0], dtype=np.int64)
    for i in range(values.shape[0]):
        out[i] = max(_mod_inverse(values[i], d), 0)
    return out


@_kernel
def _fired_rows(residuals, active, matchable):
    """
    The shots of `active` that still have a residual on a matchable detector.

    Args:
        residuals: (shots, num_detectors) int64 values mod q.
        active: int64 row indices into `residuals`.
        matchable: (matching nodes,) bool, True for the detectors that have an edge.

    Returns:
        tuple: (kept, fired). kept lists the rows of `active` with a non-zero residual on a
            matchable detector, in order, and fired[i] is the uint8 syndrome PyMatching gets for
            row kept[i]: 1 where the residual is non-zero and the detector is matchable.
    """
    n_nodes = matchable.shape[0]
    fired = np.zeros((active.shape[0], n_nodes), dtype=np.uint8)
    kept = np.empty(active.shape[0], dtype=np.int64)
    m = 0
    for i in range(active.shape[0]):
        s = active[i]
        hit = False
        for t in range(n_nodes):
            if matchable[t] and residuals[s, t] != 0:
                fired[m, t] = 1
                hit = True
        if hit:
            kept[m] = s
            m += 1
    return kept[:m], fired[:m]


def _edges_call(matching):
    """
    The function that decodes one shot, given as its sorted fired node indices, to matched edges.

    `pymatching.Matching.decode_to_edges_array` takes a dense syndrome, turns it into these
    indices with `np.nonzero` and hands them to its compiled graph. This returns the compiled
    graph's method itself, which skips that conversion and returns the same edges, or a wrapper
    around the public method when the installed PyMatching has no such graph attribute.
    """
    graph = getattr(matching, "_matching_graph", None)
    if graph is not None and hasattr(graph, "decode_to_edges_array"):
        return graph.decode_to_edges_array
    n = matching.num_detectors
    def decode(events):
        syndrome = np.zeros(n, dtype=np.uint8)
        syndrome[events] = 1
        return matching.decode_to_edges_array(syndrome)
    return decode


@_kernel
def _fired_events(residuals, active, matchable):
    """
    The shots of `active` that still have a residual on a matchable detector, with the indices
    of those detectors.

    Args:
        residuals: (shots, num_detectors) int64 values mod q.
        active: int64 row indices into `residuals`.
        matchable: (matching nodes,) bool, True for the detectors that have an edge.

    Returns:
        tuple: (kept, ptr, events). kept lists the rows of `active` with a non-zero residual on
            a matchable detector, in order. Row kept[i] has the detection events
            events[ptr[i]:ptr[i + 1]]: its matchable detectors with a non-zero residual, in
            increasing order, as int64. These are the indices `np.nonzero` gives on the row of
            `_fired_rows`. Time is linear in len(active) times the number of matching nodes,
            and memory is linear in the number of events.
    """
    n_nodes = matchable.shape[0]
    kept = np.empty(active.shape[0], dtype=np.int64)
    ptr = np.zeros(active.shape[0] + 1, dtype=np.int64)
    total = 0
    for i in range(active.shape[0]):
        s = active[i]
        for t in range(n_nodes):
            if matchable[t] and residuals[s, t] != 0:
                total += 1
    events = np.empty(total, dtype=np.int64)
    m = 0
    e = 0
    for i in range(active.shape[0]):
        s = active[i]
        start = e
        for t in range(n_nodes):
            if matchable[t] and residuals[s, t] != 0:
                events[e] = t
                e += 1
        if e > start:
            kept[m] = s
            m += 1
            ptr[m] = e
    return kept[:m], ptr[:m + 1], events


@_kernel
def _distinct_events(residuals, active, matchable):
    """
    `_fired_events`, and for each kept row the first kept row with the same events.

    One kernel for both steps, so that a process loads one cached kernel for them.

    Returns:
        tuple: (kept, ptr, events, rep). kept, ptr and events are those of `_fired_events`,
            and rep is `_first_equal(ptr, events, _event_hashes(ptr, events))`.
    """
    kept, ptr, events = _fired_events(residuals, active, matchable)
    return kept, ptr, events, _first_equal(ptr, events, _event_hashes(ptr, events))


@_kernel
def _event_hashes(ptr, events):
    """
    A 64-bit FNV-1a hash of each row's events: row i has events[ptr[i]:ptr[i + 1]].

    Equal rows get equal hashes. Unequal rows may collide, and `_first_equal` compares the
    events themselves, so a collision costs time and never changes a result.
    """
    n = ptr.shape[0] - 1
    out = np.empty(n, dtype=np.uint64)
    for i in range(n):
        h = np.uint64(14695981039346656037)
        for j in range(ptr[i], ptr[i + 1]):
            h = (h ^ np.uint64(events[j])) * np.uint64(1099511628211)
        h = (h ^ np.uint64(ptr[i + 1] - ptr[i])) * np.uint64(1099511628211)
        out[i] = h
    return out


@_kernel
def _first_equal(ptr, events, hashes):
    """
    For each row, the first row (lowest index) with exactly the same events.

    An open-addressing table with linear probing holds the first row of each distinct set of
    events, at a slot chosen by its hash. A row probes from its own slot, compares the events of
    every first row with an equal hash it meets, and either finds its first row or takes the
    empty slot it reaches.

    Args:
        ptr, events: Row i has the events events[ptr[i]:ptr[i + 1]].
        hashes: uint64 hash of each row. Equal rows must have equal hashes; any such function
            gives the same result.

    Returns:
        int64 array rep, rep[i] <= i, with rep[rep[i]] == rep[i]: row i and row rep[i] have
            equal events, and rep[i] is the lowest such row. Expected time is linear in the
            number of events when hashes rarely collide, and memory is linear in the rows.
    """
    n = ptr.shape[0] - 1
    size = 2
    while size < 2 * n:
        size *= 2
    mask = np.uint64(size - 1)
    table = np.full(size, -1, dtype=np.int64)
    rep = np.empty(n, dtype=np.int64)
    for i in range(n):
        slot = np.int64(hashes[i] & mask)
        length = ptr[i + 1] - ptr[i]
        while True:
            r = table[slot]
            if r < 0:
                table[slot] = i
                rep[i] = i
                break
            if hashes[r] == hashes[i] and ptr[r + 1] - ptr[r] == length:
                same = True
                for j in range(length):
                    if events[ptr[i] + j] != events[ptr[r] + j]:
                        same = False
                        break
                if same:
                    rep[i] = r
                    break
            slot = (slot + 1) & (size - 1)
    return rep


@_kernel
def _lift_pass(residuals, out, shots, pairs, starts, adj_start, adj_other, adj_edge,
               edge_u, edge_v, coef_u, coef_v, inv_u, inv_v, obs, d, record=None,
               record_count=None):
    """
    Peels the matched edges of one pass for every shot in `shots`, as described in step 4 of the
    module docstring.

    Shot shots[i] has the matched pairs pairs[starts[i]:starts[i + 1]], in PyMatching's order.
    Within a shot, the matched edges are numbered by their position in that list, and each
    detector they touch keeps how many of them it still has (`count`) and the XOR of their
    positions (`xor`), which is the remaining edge's position once the count is 1.

    The order of peeling decides which detector of a tree without a boundary keeps the
    residual, so it follows the Python reference exactly:
    1. Detectors are listed in the order they are first touched: for each pair in order, the
       edge's edge_u end, then its edge_v end unless that is the boundary.
    2. The initial stack holds the detectors of that list with one edge, in list order.
    3. The detector on top of the stack is taken, and skipped unless it still has one edge.
    4. A detector whose count drops to 1 while peeling is pushed on top of the stack.
    Each detector is pushed at most once (counts only fall), so the stack needs no more room than
    the list. Edges left when the stack is empty would form a cycle, which a minimum-weight
    matching with positive weights does not contain, so they are ignored.

    Every product is of two values below q < 2**31, so it fits int64, and every sum or difference
    is reduced mod q before the next product. Time is linear in the number of pairs times the
    smaller degree of each pair's two detectors (the edge lookup), and scratch space is linear in
    num_detectors.

    Args:
        residuals: (shots, num_detectors) int64 values mod q, updated in place.
        out: (shots, num_observables) int64 predictions mod q, updated in place.
        shots: The rows of `residuals` and `out` this pass works on.
        pairs: (pairs, 2) int64 node pairs from PyMatching, -1 for the boundary.
        starts: len(shots) + 1 offsets into `pairs`.
        adj_start, adj_other, adj_edge: The adjacency lists of the matching graph (see _build).
        edge_u, edge_v: The two ends of each edge, edge_v -1 for the boundary.
        coef_u, coef_v: Each edge's coefficient at edge_u and at edge_v, mod q.
        inv_u, inv_v: Their inverses mod q, 0 where there is none.
        obs: (edges, num_observables) observable coefficients of each edge, mod q.
        d: The dimension.
        record, record_count: Optional. record is a (len(pairs), 3) int64 array and
            record_count an int64 array of length 1 holding 0. Each edge peeled with a non-zero
            power a is written as the row (shot, edge, a) of record, at record_count[0], which
            is then incremented. Without them (the default) nothing is recorded, and numba
            compiles the kernel without the step.

    Returns:
        tuple: (status, x, y). status is _OK, _NO_EDGE (no edge joins the pair (x, y)), or
            _NOT_INVERTIBLE (edge x has a coefficient without an inverse at detector y). The
            kernel stops at the first error, so rows of an unfinished pass are partly peeled.
    """
    num_detectors = residuals.shape[1]
    num_observables = out.shape[1]
    max_pairs = 0
    for i in range(shots.shape[0]):
        max_pairs = max(max_pairs, starts[i + 1] - starts[i])
    count = np.zeros(num_detectors, dtype=np.int64)
    xor = np.zeros(num_detectors, dtype=np.int64)
    stamp = np.full(num_detectors, -1, dtype=np.int64)   # the last shot that touched a detector
    edges = np.empty(max_pairs, dtype=np.int64)
    touched = np.empty(2 * max_pairs, dtype=np.int64)
    stack = np.empty(2 * max_pairs, dtype=np.int64)
    for i in range(shots.shape[0]):
        s = shots[i]
        first = starts[i]
        n_pairs = starts[i + 1] - first
        for j in range(n_pairs):
            a = pairs[first + j, 0]
            b = pairs[first + j, 1]
            if a < 0:
                a, b = b, a
            k = -1
            if 0 <= a < num_detectors:
                if 0 <= b < num_detectors and (adj_start[b + 1] - adj_start[b]
                                               < adj_start[a + 1] - adj_start[a]):
                    a, b = b, a   # search the shorter adjacency list
                for t in range(adj_start[a], adj_start[a + 1]):
                    if adj_other[t] == b:
                        k = adj_edge[t]
                        break
            if k < 0:
                return _NO_EDGE, pairs[first + j, 0], pairs[first + j, 1]
            edges[j] = k
        n_touched = 0
        for j in range(n_pairs):
            k = edges[j]
            for end in range(2):
                n = edge_u[k] if end == 0 else edge_v[k]
                if n < 0:
                    continue
                if stamp[n] != i:
                    stamp[n] = i
                    count[n] = 0
                    xor[n] = 0
                    touched[n_touched] = n
                    n_touched += 1
                count[n] += 1
                xor[n] ^= j
        top = 0
        for t in range(n_touched):
            if count[touched[t]] == 1:
                stack[top] = touched[t]
                top += 1
        while top > 0:
            top -= 1
            n = stack[top]
            if count[n] != 1:
                continue
            j = xor[n]
            count[n] = 0
            xor[n] = 0
            k = edges[j]
            u = edge_u[k]
            v = edge_v[k]
            inv = inv_u[k] if n == u else inv_v[k]
            if inv == 0:
                return _NOT_INVERTIBLE, k, n
            a = residuals[s, n] * inv % d
            if a != 0:
                residuals[s, u] = (residuals[s, u] - a * coef_u[k]) % d
                if v >= 0:
                    residuals[s, v] = (residuals[s, v] - a * coef_v[k]) % d
                for o in range(num_observables):
                    out[s, o] = (out[s, o] + a * obs[k, o]) % d
                if record is not None:
                    r = record_count[0]
                    record[r, 0] = s
                    record[r, 1] = k
                    record[r, 2] = a
                    record_count[0] = r + 1
            other = v if n == u else u
            if other >= 0:
                count[other] -= 1
                xor[other] ^= j
                if count[other] == 1:
                    stack[top] = other
                    top += 1
    return _OK, 0, 0


class MatchingDecoder(Decoder, name="pymatching"):
    """
    Minimum-weight perfect matching (PyMatching) on binarized syndromes, lifted back to Z_q.

    Settings:
        hyperedges: What to do with lines that touch 3 or more detectors.
            "decompose" (default): split each into multiples of existing edges, and leave out the
                ones that cannot be split (CompiledMatchingDecoder.num_dropped_hyperedges counts
                them).
            "raise": the same, but raise a ValueError for any line that cannot be split.
            "drop": leave every hyperedge out.
        matching_passes: How many times to match and peel each shot (at least 1). Every pass
            after the first works on the residual the passes before it left (see the module
            docstring).
        edges: Where the lines come from (see decoders/edges.py).
            "lines": `dem.to_lines()`. Exact, and it grows with q.
            "generators": `dem.to_generator_lines()`, one line per basis vector of each
                mechanism, with the mechanism's probability. Its size does not depend on q. The
                basis prefers vectors on one or two detectors, so most of its lines are edges,
                and the rest go through `hyperedges` like any other line. An edge that is a
                basis vector gets the weight "lines" would give it when the other lines of its
                mechanism decompose onto the basis (those lines merge to the mechanism's
                probability). Edges that only exist as combinations of basis vectors are missing
                from the graph, so a fault along one is matched as two edges.
            "auto" (default): "lines" when no mechanism makes more than
                `edges.AUTO_MAX_LINES_PER_MECHANISM` lines, "generators" otherwise. This depends
                on q and the ranks of the noise model, not on the size of the code.
            The compiled decoder holds the resolved choice in its `edges` attribute.
            Table mechanisms (general Pauli channels) become first-order lines under every
            choice, at most one per row of the table (see decoders/edges.py). The compiled
            decoder then has `approximate_tables = True`, and the results rows of the task have
            `"approximate_tables": true` in their settings.
        fast: False (default) or True. True gives PyMatching only the observables of each edge
            as its fault ids, as stim does, where the default adds fault ids up to 65 so that
            the predictions are those of the lift (see `CompiledMatchingDecoder._decode_batch`).
            PyMatching then reads the predictions off 64-bit masks, which is faster. The
            correction it picks has the same total weight, but between two matched detection
            events the masks may follow another path of the same weight, so a prediction can
            change only on a shot that has two or more corrections of minimum weight with
            different observables. Where the minimum-weight correction is unique, the
            predictions are equal. Fast predictions are deterministic like the default's: the
            same shots give the same predictions on every platform. With the default, the
            predictions, the fingerprint and the results rows are those of the decoder before
            this setting existed. True takes effect where `decode_shots` decodes a block with
            one `decode_batch` call (q = 2, see `_batch_applies`) and the model has at most 64
            observables. Elsewhere the decoder decodes as the default does, and the reasons are
            as follows:
            1. At q >= 3 every pass must lift each matched edge to a power in Z_q, and only
               `decode_to_edges_array` returns the matched edges. decode_batch returns the
               observables mod 2 only.
            2. At q = 2, a graph with an edge weight that PyMatching rounds to 0 goes shot by
               shot through the lift in both settings.
            3. With more than 64 observables, PyMatching needs more than 64 fault ids and reads
               the observables off the matched edges in both settings.
            4. `decode_shots_with_lines` (correction="exact") names the lines behind each
               matched edge, so it lifts shot by shot.
            In a block that PyMatching refuses (a shot with odd parity in a component without
            a boundary), True decodes each shot alone with the same masks, so that a shot's
            prediction does not depend on the other shots of its block, and the shot that
            PyMatching refuses predicts no shift, as with the default.
            A task decoded with True records `"fast": true` in its settings, so its rows are
            never summed with rows decoded with the default. To use it, pass an instance:
            `custom_decoders={"pymatching_fast": MatchingDecoder(fast=True)}`.
    """

    # 2: predictions are those of version 1. The bump keeps results apart now that the task id
    # holds no decoder setting. Version 1 hashed the edge model into the id when "auto" resolved
    # to "generators" (a mechanism with more than 8 lines, such as rank 2 at q >= 11). Without
    # that term such a task would get the id that results decoded on lines had before the
    # `edges` setting existed, and those rows record no settings, so nothing would refuse to sum
    # them with rows decoded on generators.
    version = 2

    # The default for instances pickled before `fast` existed (they have no such attribute).
    fast = False

    # Compiled decoders have decode_shots_with_lines, for correction="exact".
    names_lines = True

    def __init__(self, hyperedges: str = "decompose", matching_passes: int = 4, edges: str = "auto",
                 fast: bool = False):
        check_edges(edges)
        if hyperedges not in HYPEREDGE_MODES:
            raise ValueError(f"hyperedges must be one of {HYPEREDGE_MODES}, got {hyperedges!r}")
        if not isinstance(matching_passes, int) or isinstance(matching_passes, bool) or matching_passes < 1:
            raise ValueError(f"matching_passes must be an integer >= 1, got {matching_passes!r}")
        if not isinstance(fast, (bool, np.bool_)):
            raise ValueError(f"fast must be True or False, got {fast!r}")
        fast = bool(fast)
        # `fast` enters the settings only when it is True, so that the default keeps the
        # fingerprint and the results rows it had before the setting existed.
        super().__init__(hyperedges=hyperedges, matching_passes=matching_passes, edges=edges)
        if fast:
            self.params["fast"] = True
        self.hyperedges = hyperedges
        self.matching_passes = matching_passes
        self.edges = edges
        self.fast = fast

    def resolved_params(self, dem: DetectorErrorModel) -> dict:
        """
        The settings with `edges` resolved for this model ("auto" becomes what it picks), and
        `"approximate_tables": True` when the model has a table mechanism. `fast` is omitted when
        the model's dimension or observable count prevents the fast path.
        """
        settings = resolved_settings(self.params, self.edges, dem)
        if self.fast and (dem.dimension != 2 or not 1 <= dem.num_observables <= 64):
            settings.pop("fast")
        return settings

    def _edges_from_lines(self, lines: DetectorErrorModel, d: int, nd: int, no: int) -> tuple:
        """
        The matching edges of the line mechanisms `lines`, built in Python: (edge_u, edge_cu,
        edge_v, edge_cv, edge_obs, edge_weight, dropped), as `compile_decoder_for_dem` takes them.
        """
        # 1. Edges (lines on 1 or 2 detectors), merged by line.
        edge_prob: dict[tuple, float] = {}
        hyper: list[tuple[tuple, float]] = []
        for mech in lines.mechanisms:
            key = _canonical(mech.generators[0], d)
            n_det = sum(1 for t, _ in key if t < nd)
            if n_det == 0:
                continue                  # moves only observables: no decoder can see it
            if n_det <= 2:
                prev = edge_prob.get(key)
                edge_prob[key] = mech.probability if prev is None else _merge_pair(prev, mech.probability)
            else:
                hyper.append((key, mech.probability))

        # 2. Hyperedges, split into multiples of existing edges where possible.
        by_detector: dict[int, list[tuple]] = defaultdict(list)
        for key in edge_prob:
            for t, _ in key:
                if t < nd:
                    by_detector[t].append(key)
        dropped = 0
        for key, p in hyper:
            parts = None if self.hyperedges == "drop" else _decompose(dict(key), nd, d, by_detector)
            if parts is None:
                if self.hyperedges == "raise":
                    raise ValueError(f"cannot decompose the hyperedge {key} into edges of the "
                                     f"matching graph (hyperedges='decompose' leaves such "
                                     f"lines out)")
                dropped += 1
                continue
            for part in parts:
                edge_prob[part] = _merge_pair(edge_prob[part], p)

        # 3. One matching edge per detector pair.
        groups: dict[tuple[int, int], list[tuple[tuple, float]]] = defaultdict(list)
        for key, p in edge_prob.items():
            dets = [t for t, _ in key if t < nd]
            pair = (dets[0], dets[1]) if len(dets) == 2 else (dets[0], -1)
            groups[pair].append((key, p))

        m = len(groups)
        edge_u = np.empty(m, dtype=np.int64)
        edge_v = np.empty(m, dtype=np.int64)
        edge_cu = np.empty(m, dtype=np.int64)
        edge_cv = np.zeros(m, dtype=np.int64)
        edge_obs = np.zeros((m, no), dtype=np.int64)
        edge_weight = np.empty(m, dtype=np.float64)
        for k, ((u, v), members) in enumerate(sorted(groups.items())):
            key, _ = max(members, key=lambda kp: kp[1])
            coef = dict(key)
            edge_u[k], edge_v[k] = u, v
            edge_cu[k] = coef[u]
            if v >= 0:
                edge_cv[k] = coef[v]
            for t, c in key:
                if t >= nd:
                    edge_obs[k, t - nd] = c
            # Chance that at least one line on this pair makes a non-zero shift.
            q = 1.0 - math.prod(1.0 - p * (d - 1) / d for _, p in members)
            q = min(max(q, _MIN_Q), 0.5)
            edge_weight[k] = math.log((1.0 - q) / q)

        return edge_u, edge_cu, edge_v, edge_cv, edge_obs, edge_weight, dropped

    def compile_decoder_for_dem(self, dem: DetectorErrorModel) -> CompiledMatchingDecoder:
        d = dem.dimension
        nd, no = dem.num_detectors, dem.num_observables
        # The edges in one native call for a model on "lines" without table mechanisms, else from
        # arrays in numba where it can (see decoders/_matching_edges.py), else from the line
        # mechanisms in Python. All three give the same edges bit for bit.
        check_edges(self.edges)
        columns = None
        edges = native_matching_edges(dem, self.edges, self.hyperedges, _MIN_Q, AUTO_MAX_LINES_PER_MECHANISM,
                                      _MAX_EDGE_WEIGHT)
        if edges is not None:
            edges, columns, resolved = edges
            tables = False
        else:
            resolved = resolve_edges(self.edges, dem)
            edges = matching_edge_arrays(dem, resolved, self.hyperedges, _MIN_Q)
            if edges is None:
                edges = self._edges_from_lines(edge_model(dem, resolved), d, nd, no)
            tables = has_tables(dem)
        edge_u, edge_cu, edge_v, edge_cv, edge_obs, edge_weight, dropped = edges

        compiled = CompiledMatchingDecoder(
            dimension=d, num_detectors=nd, num_observables=no,
            edge_u=edge_u, edge_cu=edge_cu, edge_v=edge_v, edge_cv=edge_cv,
            edge_obs=edge_obs, edge_weight=edge_weight, num_dropped_hyperedges=dropped,
            matching_passes=self.matching_passes, fast=self.fast, _columns=columns)

        compiled.edges = resolved              # "lines" or "generators": what the lines were built from
        compiled.approximate_tables = tables
        compiled._lines_model = dem            # read on the first decode_shots_with_lines call
        return compiled

def _decompose(vec: dict[int, int], nd: int, d: int,
               by_detector: dict[int, list[tuple]]) -> list[tuple] | None:
    """
    Writes `vec` (sparse, mod q) as a sum of multiples of edge lines, or returns None if it cannot.

    The lowest detector in `vec` has to be covered by some edge e within vec's detectors. The
    multiple of e is then fixed: it has to cancel that detector. The search recurses on what is left.
    """
    dets = sorted(t for t in vec if t < nd)
    if not dets:
        return [] if not vec else None   # an observable change left over cannot be explained
    first = dets[0]
    support = set(dets)
    for key in by_detector.get(first, ()):
        coef = dict(key)
        if not {t for t in coef if t < nd} <= support:
            continue
        c = vec[first] * pow(coef[first], -1, d) % d
        rest = dict(vec)
        for t, v in coef.items():
            r = (rest.get(t, 0) - c * v) % d
            if r:
                rest[t] = r
            else:
                rest.pop(t, None)
        sub = _decompose(rest, nd, d, by_detector)
        if sub is not None:
            return [key, *sub]
    return None


def _warm_up(calls: int = 10) -> None:
    """
    Builds a two-detector decoder `calls` times on the native path, so that the first decoders a
    program builds do not pay for the steps done once per process (the caches of this module and
    of `_matching_edges`, PyMatching's loader) or for a cold interpreter (Python specializes code
    on its first runs). Nothing where sdim._native is not loaded: the numba path would compile
    its kernels here. Any error is left for a real build to raise.
    """
    try:
        from sdim._backend import _native
        from sdim.dem import DetectorErrorModel, ErrorMechanism

        if _native() is None:
            return
        dem = DetectorErrorModel(2, 2, 1, [ErrorMechanism(0.01, [{0: 1, 1: 1}]),
                                           ErrorMechanism(0.02, [{0: 1, 2: 1}]),
                                           ErrorMechanism(0.01, [{0: 1}, {1: 1}])])
        decoder = MatchingDecoder()
        for _ in range(calls):
            decoder.compile_decoder_for_dem(dem)
    except Exception:
        pass


_warm_up()
