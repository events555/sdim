"""
_window.py -- a prototype of decoding a long memory experiment in windows of rounds.

Not a registered decoder and not public: nothing in shepherd calls it, and its names may change.
`benchmarks/bench_window_decoding.py` measures its time per round and its logical error rate
against decoding all rounds at once.

A memory experiment repeats one round, so its decoder graph repeats too. `Rounds` reads the graph
of a short experiment, checks that its middle rounds hold the same edges, and then gives the edges
of an experiment of any length without building it.

`WindowDecoder` decodes with the usual sliding window (E. Dennis et al., "Topological quantum
memory", 2002, section VI.B). A window is `commit` rounds followed by `buffer` rounds:

  1. Its graph holds the edges whose first detector is in the window. An edge that reaches past
     the end of the window keeps the detectors inside, so it leads to the boundary there.
  2. The window's syndrome is decoded with that graph.
  3. The edges of the correction whose first detector is in the `commit` rounds are kept. Their
     observables count towards the prediction, and what they add to later detectors is taken off
     the syndrome. The other edges are dropped.
  4. The window moves on by `commit` rounds. The last window ends with the experiment and keeps
     its whole correction.

All windows in the middle share one decoder, so there are only a few decoders to build, and the
memory is that of one window whatever the number of rounds. The prediction can differ from that
of the whole graph where a correction of a window depends on rounds after its buffer. A buffer of
about the code distance makes that as rare as a logical error.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from shepherd.decoders.pymatching_binarized_qudit_syndromes import CompiledMatchingDecoder
from shepherd.decoders.union_find import CompiledUnionFind


class Rounds:
    """
    Things that touch detectors (edges, error mechanisms), by the round of their first detector,
    read from a short experiment and repeated for a longer one.

    Args:
        items: (value, vectors) for each thing. A vector is a dict {target: coefficient}, where
            the targets from num_detectors on are observables.
        layout: The number of detectors in the first round, in each round between, and in the last.
        num_detectors: Of the short experiment. It fixes its number of rounds.

    Raises:
        ValueError: the layout does not fit num_detectors, or the middle rounds differ.
    """

    def __init__(self, items, layout: tuple[int, int, int], num_detectors: int):
        self.layout = first, middle, last = layout
        between, odd = divmod(num_detectors - first - last, middle)
        if odd or between < 1:
            raise ValueError(f"{num_detectors} detectors are not rounds of {first}, {middle}, ..., {last}")
        self.short = between + 2
        groups = [[] for _ in range(self.short)]
        self.span = 0                          # the most rounds from an item's first detector to its last
        for value, vectors in items:
            places = [[(*self.place(t, self.short), c) if t < num_detectors else (None, t - num_detectors, c)
                       for t, c in sorted(vector.items())] for vector in vectors]
            rounds = [r for vector in places for r, _, _ in vector if r is not None]
            if not rounds:
                continue                       # it touches no detector
            begin = min(rounds)
            self.span = max(self.span, max(rounds) - begin)
            groups[begin].append((value, tuple(tuple((None if r is None else r - begin, at, c)
                                                     for r, at, c in vector) for vector in places)))
        self.groups = [sorted(group, key=repr) for group in groups]
        middle_round = self.short // 2
        repeated = self.groups[middle_round]
        self.head = middle_round
        while self.head > 0 and self.groups[self.head - 1] == repeated:
            self.head -= 1
        end = middle_round + 1
        while end < self.short and self.groups[end] == repeated:
            end += 1
        self.tail = self.short - end
        if end - self.head < 3:
            raise ValueError(f"the {self.short} rounds do not repeat in the middle: use a longer experiment")

    def place(self, target: int, rounds: int) -> tuple[int, int]:
        """The round of a detector of an experiment of `rounds` rounds, and its place in it."""
        first, middle, _ = self.layout
        if target < first:
            return 0, target
        at, place = divmod(target - first, middle)
        if at + 1 >= rounds:                   # a last round larger than the ones between
            at, place = rounds - 2, target - first - (rounds - 2) * middle
        return at + 1, place

    def start(self, r: int, rounds: int) -> int:
        """The first detector of round r, or the number of detectors for r = rounds."""
        first, middle, last = self.layout
        if r == 0:
            return 0
        return first + (r - 1) * middle if r < rounds else first + (rounds - 2) * middle + last

    def kind(self, r: int, rounds: int) -> int:
        """The round of the short experiment that round r of one of `rounds` rounds repeats."""
        if r < self.head:
            return r
        if r >= rounds - self.tail:
            return self.short - (rounds - r)
        return self.head

    def items(self, begin: int, end: int, rounds: int):
        """(round, value, vectors) of the items that start in rounds [begin, end), as `groups` holds them."""
        if rounds < self.head + self.tail + 1:
            raise ValueError(f"at least {self.head + self.tail + 1} rounds are needed, not {rounds}")
        for r in range(begin, end):
            for value, vectors in self.groups[self.kind(r, rounds)]:
                yield r, value, vectors


def edge_rounds(compiled, layout: tuple[int, int, int]) -> Rounds:
    """The `Rounds` of the edges of a compiled matching or union-find decoder."""
    nd = compiled.num_detectors
    observables = np.asarray(compiled.edge_obs, dtype=np.int64).reshape(-1, compiled.num_observables).tolist()
    if isinstance(compiled, CompiledUnionFind):
        ends = [dict(zip(dets, coefs)) for dets, coefs in zip(compiled.edge_dets, compiled.edge_coefs)]
        values = compiled.edge_prob.tolist()
    else:
        columns = (compiled.edge_u, compiled.edge_cu, compiled.edge_v, compiled.edge_cv)
        ends = [{u: cu, v: cv} if v >= 0 else {u: cu}
                for u, cu, v, cv in zip(*(np.asarray(c).tolist() for c in columns))]
        values = compiled.edge_weight.tolist()
    return Rounds(((value, [{**end, **{nd + o: c for o, c in enumerate(row) if c}}])
                   for value, end, row in zip(values, ends, observables)), layout, nd)


class _Window:
    """The decoder of rounds [begin, end), and what its edges do outside the window."""

    def __init__(self, like, edges: Rounds, begin: int, end: int, rounds: int):
        offset, stop = edges.start(begin, rounds), edges.start(end, rounds)
        beyond = min(end + edges.span, rounds)
        self.width = stop - offset
        self.reach = edges.start(beyond, rounds) - offset
        no = like.num_observables
        found = defaultdict(list)
        for r, value, (vector,) in edges.items(begin, end, rounds):
            full = [(edges.start(r + dt, rounds) + at - offset, c) for dt, at, c in vector if dt is not None]
            inside = [(t, c) for t, c in full if t < self.width]
            row = [0] * no
            for dt, o, c in vector:
                if dt is None:
                    row[o] = c
            found[tuple(t for t, _ in inside)].append((value, r - begin, inside, full, row))
        # Edges that the end of the window cut to the same detectors become one.
        matching = isinstance(like, CompiledMatchingDecoder)
        kept, values = [], []
        for _, same in sorted(found.items()):
            if matching:                       # the values are weights, log((1 - t) / t)
                kept.append(min(same, key=lambda edge: edge[0]))
                miss = math.prod(1.0 / (1.0 + math.exp(-edge[0])) for edge in same) if len(same) > 1 else None
                values.append(same[0][0] if miss is None else max(0.0, math.log(miss / (1.0 - miss))))
            else:
                best = {}
                for edge in same:              # the same detectors may keep several ratios of coefficients
                    scale = pow(edge[2][0][1], -1, like.dimension)
                    ratio = tuple(c * scale % like.dimension for _, c in edge[2])
                    if ratio not in best or edge[0] > best[ratio][0]:
                        best[ratio] = edge
                kept.extend(best.values())
                values.extend(edge[0] for edge in best.values())
        self.edge_round = np.array([edge[1] for edge in kept], dtype=np.int64)
        self.edge_obs = np.array([edge[4] for edge in kept], dtype=np.int64).reshape(len(kept), no)
        self.full_ptr = np.zeros(len(kept) + 1, dtype=np.int64)
        np.cumsum([len(edge[3]) for edge in kept], out=self.full_ptr[1:])
        self.full_det = np.array([t for edge in kept for t, _ in edge[3]], dtype=np.int64)
        self.full_coef = np.array([c for edge in kept for _, c in edge[3]], dtype=np.int64)
        common = {"dimension": like.dimension, "num_detectors": self.width, "num_observables": no,
                  "edge_obs": self.edge_obs}
        if matching:
            def side(k, default, part):
                return np.array([edge[2][k][part] if len(edge[2]) > k else default for edge in kept], dtype=np.int64)
            self.decoder = CompiledMatchingDecoder(
                **common, edge_u=side(0, -1, 0), edge_cu=side(0, 0, 1), edge_v=side(1, -1, 0),
                edge_cv=side(1, 0, 1), edge_weight=np.array(values, dtype=np.float64),
                matching_passes=like.matching_passes, fast=like.fast)
        else:
            self.decoder = CompiledUnionFind(
                **common, edge_dets=[tuple(t for t, _ in edge[2]) for edge in kept],
                edge_coefs=[tuple(c for _, c in edge[2]) for edge in kept],
                edge_prob=np.array(values, dtype=np.float64), max_cluster_cells=like.max_cluster_cells)
        # `decode_shots_with_lines` then names the edges themselves.
        self.decoder.edge_line_scale = np.ones(len(kept), dtype=np.int64)
        self.decoder.edge_line = np.arange(len(kept), dtype=np.int64)


class WindowDecoder:
    """
    Decodes a memory experiment of any number of rounds in windows (see the module docstring).

    Args:
        compiled: The compiled matching or union-find decoder of a short experiment.
        layout: The number of detectors in its first round, in each round between, and in the last.
        commit: The rounds a window keeps, at least 1.
        buffer: The rounds a window looks ahead, at least the most rounds that one edge spans.
    """

    def __init__(self, compiled, layout: tuple[int, int, int], commit: int, buffer: int):
        self.like = compiled
        self.edges = edge_rounds(compiled, layout)
        if commit < 1 or buffer < max(1, self.edges.span):
            raise ValueError(f"commit must be at least 1 and buffer at least {max(1, self.edges.span)}")
        self.commit, self.buffer = commit, buffer
        self._windows = {}

    def rounds_of(self, num_detectors: int) -> int:
        first, middle, last = self.edges.layout
        between, odd = divmod(num_detectors - first - last, middle)
        if odd or between < 1:
            raise ValueError(f"{num_detectors} detectors are not rounds of {first}, {middle}, ..., {last}")
        return between + 2

    def whole(self, rounds: int):
        """The decoder of all rounds at once."""
        return _Window(self.like, self.edges, 0, rounds, rounds).decoder

    def window(self, begin: int, end: int, rounds: int) -> _Window:
        edges = self.edges
        key = (tuple(edges.kind(r, rounds) for r in range(begin, end)), min(rounds - end, edges.span + 1), begin == 0)
        found = self._windows.get(key)
        if found is None:
            found = self._windows[key] = _Window(self.like, edges, begin, end, rounds)
        return found

    def decode_shots(self, detections: np.ndarray) -> np.ndarray:
        """Predictions for a (shots, num_detectors) batch, as the decoders' `decode_shots` gives them."""
        rounds = self.rounds_of(detections.shape[1])
        q, edges = self.like.dimension, self.edges
        shots = detections.shape[0]
        out = np.zeros((shots, self.like.num_observables), dtype=np.int64)
        carry = np.zeros((shots, 0), dtype=np.int64)      # what the kept edges added past the last commit
        begin = 0
        while begin < rounds:
            end = min(begin + self.commit + self.buffer, rounds)
            keep = self.commit if end < rounds else end - begin
            window = self.window(begin, end, rounds)
            offset = edges.start(begin, rounds)
            syndrome = np.zeros((shots, max(window.reach, carry.shape[1])), dtype=np.int64)
            syndrome[:, :window.width] = detections[:, offset:offset + window.width]
            syndrome[:, :carry.shape[1]] -= carry
            syndrome[:, :window.width] %= q
            _, ptr, edge, power = window.decoder.decode_shots_with_lines(syndrome[:, :window.width])
            shot = np.repeat(np.arange(shots), np.diff(ptr))
            kept = window.edge_round[edge] < keep
            shot, edge, power = shot[kept], edge[kept], power[kept]
            np.add.at(out, shot, power[:, None] * window.edge_obs[edge] % q)
            counts = window.full_ptr[edge + 1] - window.full_ptr[edge]
            at = np.repeat(window.full_ptr[edge] - np.cumsum(counts) + counts, counts) + np.arange(counts.sum())
            added = np.zeros_like(syndrome)
            added[:, :carry.shape[1]] = carry
            np.add.at(added, (np.repeat(shot, counts), window.full_det[at]),
                      np.repeat(power, counts) * window.full_coef[at] % q)
            begin += keep
            carry = added[:, edges.start(begin, rounds) - offset:] % q if begin < rounds else added[:, :0]
        return out % q
