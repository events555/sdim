"""
pymatching_keppens.py -- the "pymatching_keppens" decoder: minimum-weight perfect matching on
a graph with one node per measurable eigenvalue of each detector, after Keppens et al., "Qudit vs.
Qubit: Simulated performance of error correction codes in higher dimensions", arXiv:2502.05992,
section 4.1 and appendix A.

Their construction, built here from a detector error model instead of a parity-check matrix:

1. Every detector k gets d - 1 eigenvalue nodes, (k, 1) ... (k, d - 1), one per non-zero value
   it can take (the paper's "q - 1 nodes for every ancilla, representing all q - 1 possible
   measurable eigenvalues"). A shot fires node (k, s) when detector k reads s != 0, so each
   detector fires at most one of its nodes and the value is kept.
2. Every *power* of an error is its own edge. A line mechanism v (see `dem.to_lines()`) at power
   a moves detector u by a * v[u] and detector w by a * v[w], so it becomes the edge
   (u, a * v[u]) -- (w, a * v[w]), or an edge to the boundary if v touches one detector. The edge
   carries the observable shift a * v[observables].
3. A line fires with probability pi and then picks a power uniformly from Z_d, so each power
   a != 0 has probability pi / d and weight log((1 - q) / q) with q = pi / d. (The paper uses
   uniform weights, which is what depolarizing noise gives.) When several (line, power) pairs give
   the same pair of nodes, the most likely one is kept.
4. Lines touching 3 or more detectors are split into existing edges, as in the "pymatching"
   decoder (the paper leaves them to the matching; a DEM has to say something about them).

The prediction is the sum of the observable shifts of the matched edges, mod d.

Unlike the binarized decoder, matching sees the syndrome values. D3=2, D5=2 is matched to the
boundary, because an edge (3, 2) -- (5, 2) would need an error that moves both by the same
amount, which this circuit's errors do not do.

The cost is that paths are only right mod 2. A path through a node (k, a) that did not fire uses
two edges at that node, that is two errors that each move detector k by a, which leaves 2a != 0
for d > 2. So chains of two or more errors through an intermediate detector are not modeled. That
is fine for a distance-3 code decoded one error at a time, the paper's setting, but limits this
decoder on larger codes and on many rounds.

The graph has num_detectors * (d - 1) nodes and an edge for every non-zero power of every line,
so it grows linearly with d by design. A mechanism of rank r splits into (d**r - 1) / (d - 1)
lines with d - 1 powers each, d**r - 1 (line, power) pairs. Compiling costs about 5 us per pair
and up to 0.8 kB per edge kept (measured from 1,000,000 to 3,000,000 pairs on chains of rank-1
lines, where every pair is an edge, and on the q = 3 surface code memory circuit from distance 11
to 21, which has 4.4 to 5.3 edges per node and 3.7 pairs per edge). A shot costs time in
proportion to the nodes and edges however few detectors fire, because its syndrome has a byte per
node and PyMatching's output an entry per edge: about 1.5 us per thousand nodes on a chain.

`compile_decoder_for_dem` therefore refuses, with a ValueError and before it splits the DEM into
lines, a graph with more than MAX_NODES = 2**20 nodes or more than MAX_EDGES = 2**21 (line, power)
pairs, the sum over mechanisms of d**rank - 1 (rows * (d - 1) for a table mechanism, which
makes at most one line per row). A graph at the pair cap takes about 10 s and at
most 1.7 GB to compile. On the surface code memory circuit the caps admit q = 3 up to about
distance 38, primes q up to 43 at distance 7, and up to 7 at distance 21. Use the "pymatching" or
"union_find" decoder beyond them.

PyMatching 2.4.0 does not return from `decode` when a lone defect lies 100 or more edges from the
only boundary of a chain with non-integer weights, which the chains of this graph can be.
shepherd/benchmarks/pymatching_long_path_hang.py reproduces it with PyMatching alone.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import TYPE_CHECKING

import numpy as np

try:
    import pymatching
except ImportError as e:
    raise ImportError(
        "The 'pymatching_keppens' decoder needs PyMatching. Install it with: pip install -e \".[mwpm]\""
    ) from e

from sdim.dem import merge_subgroup_probabilities

from shepherd.decoder import CompiledDecoder, Decoder
from shepherd.decoders._jit import _kernel
from shepherd.decoders.edges import has_tables
from shepherd.decoders.pymatching_binarized_qudit_syndromes import (
    HYPEREDGE_MODES, _MIN_Q, _canonical, _check_shape, _decompose)

if TYPE_CHECKING:
    from sdim.dem import DetectorErrorModel

# The largest graph compile_decoder_for_dem accepts (see the module docstring): matching nodes,
# num_detectors * (d - 1), and (line, power) pairs, the sum over mechanisms of d**rank - 1
# (rows * (d - 1) for a table mechanism).
MAX_NODES = 1 << 20
MAX_EDGES = 1 << 21

# decode_shots works on blocks of shots whose PyMatching output has about this many entries.
_BLOCK_ENTRIES = 1 << 22


class CompiledKeppensMatchingDecoder(CompiledDecoder):
    """
    A PyMatching graph whose eigenvalue node (detector k, value a) is node k * (d - 1) + a - 1.

    Edge j carries fault id j, so decoding a batch gives, for each shot, which edges were matched;
    the prediction is that selection times the edges' observable shifts, mod d.

    `approximate_tables` is True when the DEM had a table mechanism, whose edges come from
    first-order lines (see decoders/edges.py).
    """

    # A decoder pickled before the attribute existed was built from a model without tables.
    approximate_tables = False

    def __init__(self, *, dimension: int, num_detectors: int, num_observables: int,
                 edge_a: np.ndarray, edge_b: np.ndarray, edge_obs: np.ndarray,
                 edge_weight: np.ndarray, num_dropped_hyperedges: int = 0):
        self.dimension = dimension
        self.num_detectors = num_detectors
        self.num_observables = num_observables
        self.edge_a, self.edge_b = edge_a, edge_b      # node ids; edge_b = -1 for the boundary
        self.edge_obs = edge_obs                       # (edges, num_observables) mod d
        self.edge_weight = edge_weight
        self.num_dropped_hyperedges = num_dropped_hyperedges   # for inspection only
        self._build()

    def _build(self) -> None:
        self._matching = pymatching.Matching()
        for j, (a, b, w) in enumerate(zip(self.edge_a.tolist(), self.edge_b.tolist(),
                                          self.edge_weight.tolist())):
            if b < 0:
                self._matching.add_boundary_edge(a, fault_ids={j}, weight=w, merge_strategy="disallow")
            else:
                self._matching.add_edge(a, b, fault_ids={j}, weight=w, merge_strategy="disallow")
        self._num_nodes = self._matching.num_detectors
        has_edge = np.zeros(self.num_detectors * (self.dimension - 1), dtype=bool)
        has_edge[self.edge_a] = True
        has_edge[self.edge_b[self.edge_b >= 0]] = True
        self._matchable = has_edge[:self._num_nodes]
        # The observable shifts as the int64 (edges, num_observables) array that
        # _observable_shifts reads.
        self._obs = np.ascontiguousarray(np.asarray(self.edge_obs, dtype=np.int64)
                                         .reshape(len(self.edge_a), self.num_observables))

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        for k in ("_matching", "_num_nodes", "_matchable", "_obs"):
            state.pop(k, None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._build()

    def fired_nodes(self, detections: np.ndarray) -> np.ndarray:
        """
        (shots, num_detectors) values mod d -> (shots, matching nodes) uint8: for each detector
        reading s != 0, its eigenvalue node (k, s) is 1.
        """
        d = self.dimension
        values = np.asarray(detections, dtype=np.int64) % d
        shots = values.shape[0]
        nodes = np.zeros((shots, self.num_detectors * (d - 1)), dtype=np.uint8)
        rows, dets = np.nonzero(values)
        nodes[rows, dets * (d - 1) + values[rows, dets] - 1] = 1
        nodes = nodes[:, :self._num_nodes]
        nodes[:, ~self._matchable] = 0     # nodes without edges can never be matched
        return nodes

    def decode_shots(self, detections: np.ndarray) -> np.ndarray:
        """
        Matches each block of shots in one PyMatching call, or one shot at a time if that call
        fails. Blocks keep PyMatching's output, one entry per shot and edge, to about
        _BLOCK_ENTRIES entries.

        Args:
            detections: (shots, num_detectors) array of detector values, of any integer dtype.
                Values are taken mod d.

        Returns:
            (shots, num_observables) int64 array of predicted observable shifts mod d. A shot
            that cannot be matched (odd parity in a component without a boundary) predicts 0.

        Raises:
            ValueError: `detections` is not (shots, num_detectors).
        """
        _check_shape(detections, self.num_detectors)
        shots = detections.shape[0]
        out = np.zeros((shots, self.num_observables), dtype=np.int64)
        if self._num_nodes == 0 or self.num_observables == 0 or shots == 0:
            return out
        step = max(1, _BLOCK_ENTRIES // max(1, len(self.edge_a), self._num_nodes))
        for start in range(0, shots, step):
            syndromes = self.fired_nodes(detections[start:start + step])
            try:
                chosen = self._matching.decode_batch(syndromes)
            except ValueError:
                # Some shot has odd parity in a component without a boundary (common for d >= 5,
                # where the graph splits into components). Decode one at a time, leaving those at 0.
                chosen = np.zeros((len(syndromes), len(self.edge_a)), dtype=np.uint8)
                for s in range(len(syndromes)):
                    if syndromes[s].any():
                        try:
                            chosen[s] = self._matching.decode(syndromes[s])
                        except ValueError:
                            pass
            # The same sums as (chosen @ edge_obs) % d, without an int64 copy of `chosen`, which
            # has one column per edge (PyMatching gives one column per fault id).
            out[start:start + step] = _observable_shifts(chosen, self._obs, self.dimension)
        return out


@_kernel
def _observable_shifts(chosen, edge_obs, d):
    """
    The observable shifts of the matched edges of every shot.

    Args:
        chosen: (shots, edges) uint8 array, 1 where the shot's matching uses the edge.
        edge_obs: (edges, num_observables) int64 observable shift of each edge.
        d: The dimension.

    Returns:
        (shots, num_observables) int64 array: (chosen @ edge_obs) % d, accumulated in int64
        like the matrix product.
    """
    shots, edges = chosen.shape
    num_observables = edge_obs.shape[1]
    out = np.zeros((shots, num_observables), dtype=np.int64)
    for s in range(shots):
        for j in range(edges):
            c = np.int64(chosen[s, j])
            if c != 0:
                for o in range(num_observables):
                    out[s, o] += c * edge_obs[j, o]
        for o in range(num_observables):
            out[s, o] %= d
    return out


class KeppensMatchingDecoder(Decoder, name="pymatching_keppens"):
    """
    Keppens et al.'s qudit MWPM: one eigenvalue node per (detector, non-zero value), one edge per
    error power. See the module docstring.

    Settings:
        hyperedges: "decompose" (default), "raise" or "drop", as for the "pymatching" decoder.

    Table mechanisms (general Pauli channels) are read through `dem.to_lines(approximate=True)`:
    each becomes first-order lines, at most one per row of its table (see decoders/edges.py).
    The compiled decoder then has `approximate_tables = True`, and the results rows of the task
    have `"approximate_tables": true` in their settings.
    """

    def __init__(self, hyperedges: str = "decompose"):
        if hyperedges not in HYPEREDGE_MODES:
            raise ValueError(f"hyperedges must be one of {HYPEREDGE_MODES}, got {hyperedges!r}")
        super().__init__(hyperedges=hyperedges)
        self.hyperedges = hyperedges

    def resolved_params(self, dem: DetectorErrorModel) -> dict:
        """The settings, and `"approximate_tables": True` when the model has a table mechanism."""
        settings = dict(self.params)
        if has_tables(dem):
            settings["approximate_tables"] = True
        return settings

    def compile_decoder_for_dem(self, dem: DetectorErrorModel) -> CompiledKeppensMatchingDecoder:
        """
        Builds the eigenvalue-node graph of `dem` (see the module docstring).

        Args:
            dem: The detector error model.

        Returns:
            The compiled decoder.

        Raises:
            ValueError: the graph would have more than MAX_NODES nodes or MAX_EDGES (line, power)
                pairs, or hyperedges="raise" and a line on 3 or more detectors cannot be split
                into edges.
        """
        d = dem.dimension
        nd, no = dem.num_detectors, dem.num_observables
        nodes = nd * (d - 1)
        if nodes > MAX_NODES:
            raise ValueError(
                f"pymatching_keppens needs one matching node per detector and non-zero value, "
                f"{nd} * ({d} - 1) = {nodes}, which is above its cap of {MAX_NODES}: its graph "
                f"grows with the dimension. Use the 'pymatching' or 'union_find' decoder instead.")
        pairs = 0
        for mech in dem.mechanisms:
            # A table mechanism makes at most one line per row (see decoders/edges.py).
            table = getattr(mech, "table", None)
            pairs += d ** mech.rank - 1 if table is None else table.num_alternatives * (d - 1)
            if pairs > MAX_EDGES:
                raise ValueError(
                    f"pymatching_keppens needs one edge per line and non-zero power, more than "
                    f"its cap of {MAX_EDGES} here (the sum over mechanisms of {d}**rank - 1, or of "
                    f"rows * ({d} - 1) for a table mechanism): its "
                    f"graph grows with the dimension. Use the 'pymatching' or 'union_find' decoder "
                    f"instead.")

        # Lines on 1 or 2 detectors, with hyperedges split into them (same as "pymatching").
        line_prob: dict[tuple, float] = {}
        hyper: list[tuple[tuple, float]] = []
        for mech in dem.to_lines(approximate=True).mechanisms:
            key = _canonical(mech.generators[0], d)
            n_det = sum(1 for t, _ in key if t < nd)
            if n_det == 0:
                continue
            if n_det <= 2:
                prev = line_prob.get(key)
                line_prob[key] = (mech.probability if prev is None
                                  else merge_subgroup_probabilities(prev, mech.probability))
            else:
                hyper.append((key, mech.probability))
        by_detector: dict[int, list[tuple]] = defaultdict(list)
        for key in line_prob:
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
                line_prob[part] = merge_subgroup_probabilities(line_prob[part], p)

        # Every non-zero power of every line is an edge between (detector, value) nodes.
        def node(det: int, value: int) -> int:
            return det * (d - 1) + value - 1

        best: dict[tuple[int, int], tuple[float, np.ndarray]] = {}
        for key, p in line_prob.items():
            dets = [(t, c) for t, c in key if t < nd]
            obs = np.zeros(no, dtype=np.int64)
            for t, c in key:
                if t >= nd:
                    obs[t - nd] = c
            q = p / d
            for a in range(1, d):
                ends = sorted(node(t, a * c % d) for t, c in dets)
                pair = (ends[0], ends[1]) if len(ends) == 2 else (ends[0], -1)
                if pair not in best or q > best[pair][0]:
                    best[pair] = (q, a * obs % d)

        m = len(best)
        edge_a = np.empty(m, dtype=np.int64)
        edge_b = np.empty(m, dtype=np.int64)
        edge_obs = np.zeros((m, no), dtype=np.int64)
        edge_weight = np.empty(m, dtype=np.float64)
        for j, ((a, b), (q, obs)) in enumerate(sorted(best.items(), key=lambda kv: kv[0])):
            edge_a[j], edge_b[j] = a, b
            edge_obs[j] = obs
            q = min(max(q, _MIN_Q), 0.5)
            edge_weight[j] = math.log((1.0 - q) / q)

        compiled = CompiledKeppensMatchingDecoder(
            dimension=d, num_detectors=nd, num_observables=no, edge_a=edge_a, edge_b=edge_b,
            edge_obs=edge_obs, edge_weight=edge_weight, num_dropped_hyperedges=dropped)
        compiled.approximate_tables = has_tables(dem)
        return compiled
