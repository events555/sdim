"""
Speed of the union-find decoder: the numba kernel against the Python reference, and how the
kernel's time per shot grows with the code distance and with q.

    python benchmarks/bench_union_find.py            # all three parts
    python benchmarks/bench_union_find.py speedup    # or: distance, q, clusters

speedup   q = 2, 3, 5 on the L = 7 surface code, circuit-level noise p = 0.003 with
          two_qudit="N2", rounds = d, 20,000 sampled shots. Kernel and reference are timed
          after a warm-up call, so the one-time JIT compilation is reported apart.
distance  q = 3, the same noise, L = 3 to 21. Fits time per shot = c * L**k. The detector
          count grows as L**3 and the defects per shot with it, so k = 3 is linear in the
          circuit size. Timed for the dense entry point and for the sparse one.
q         A fixed 40 x 40 grid of detectors with a hand-built edge list (`dem.to_lines()`
          cannot list the edges at large q) and the same fault positions at every q from 3
          to 2147483629. Fits time per shot = c * q**k.
clusters  Above threshold, where one cluster spans the model and takes the sparse elimination.
          q = 3, p = 0.02 and 0.05, L = 11 to 21: time per shot with the default
          `max_cluster_cells`, the largest fill of one sparse elimination (nodes of E and
          entries of R, and the bytes they take), the growth of the process's peak memory
          during the decode, and the fitted exponents against the detector count. For L <= 15
          the same shots are decoded by the dense elimination alone, which must agree. Then
          L = 11 at p = 0.05 with generator edges for q from 3 to 2147483629.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from sdim.dem import DetectorErrorModel
from shepherd.benchmarking.ler import LogicalErrorRate
from shepherd.codes.css import surface_code
from shepherd.decoders.union_find import CompiledUnionFind, QuditUnionFindDecoder
from shepherd.noise_model import NoiseModel

P = 0.003


def _surface(q: int, L: int, shots: int):
    circuit = NoiseModel.circuit_level(q, P, two_qudit="N2").apply(
        LogicalErrorRate(q, rounds="d").build(surface_code(L, q)))
    dem = DetectorErrorModel.from_circuit(circuit)
    start = time.perf_counter()
    compiled = QuditUnionFindDecoder().compile_decoder_for_dem(dem)
    compile_time = time.perf_counter() - start
    det, obs = dem.sample(shots, seed=1)
    return compiled, np.asarray(det, dtype=np.int64), np.asarray(obs), compile_time


def _best(function, *args, repeats: int = 5) -> float:
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        function(*args)
        best = min(best, time.perf_counter() - start)
    return best


def _sparse(det: np.ndarray, q: int):
    rows, cols = np.nonzero(det % q)
    ptr = np.zeros(det.shape[0] + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(np.bincount(rows, minlength=det.shape[0]))
    return ptr, cols, det[rows, cols]


def _exponent(xs, ys) -> float:
    return float(np.polyfit(np.log(np.asarray(xs, dtype=float)), np.log(ys), 1)[0])


def speedup() -> None:
    print("kernel against reference, L = 7 surface code, circuit-level p = 0.003, 20,000 shots")
    for q in (3, 2, 5):
        compiled, det, obs, _ = _surface(q, 7, 20000)
        start = time.perf_counter()
        compiled.decode_shots(det[:200])
        first = time.perf_counter() - start
        kernel = _best(compiled.decode_shots, det)
        compiled.decode_shots_reference(det[:200])
        start = time.perf_counter()
        expected = compiled.decode_shots_reference(det)
        reference = time.perf_counter() - start
        predicted = compiled.decode_shots(det)
        print(f"  q={q}: {compiled.num_detectors} detectors, {compiled.num_edges} edges, "
              f"first call {first:.2f} s, kernel {len(det) / kernel:,.0f} shots/s, "
              f"reference {len(det) / reference:,.0f} shots/s, ratio {reference / kernel:.1f}x, "
              f"identical {np.array_equal(predicted, expected)}, "
              f"logical error rate {np.mean((predicted != obs).any(axis=1)):.5f}", flush=True)


def distance() -> None:
    print("distance sweep, q = 3, surface code, circuit-level p = 0.003, rounds = d")
    sizes, dense_times, sparse_times, defects = [], [], [], []
    for L in (3, 5, 7, 9, 11, 13, 15, 17, 19, 21):
        shots = max(2000, min(20000, 40_000_000 // (L ** 3 * 8)))
        compiled, det, _, compile_time = _surface(3, L, shots)
        sparse = _sparse(det, 3)
        compiled.decode_shots(det[:50])
        dense_time = _best(compiled.decode_shots, det, repeats=3) / shots
        sparse_time = _best(compiled.decode_shots_sparse, *sparse, repeats=3) / shots
        assert np.array_equal(compiled.decode_shots(det), compiled.decode_shots_sparse(*sparse))
        sizes.append(L)
        dense_times.append(dense_time)
        sparse_times.append(sparse_time)
        defects.append(len(sparse[1]) / shots)
        print(f"  L={L:2d}: {compiled.num_detectors:5d} detectors, {compiled.num_edges:6d} edges, "
              f"compile {compile_time:.2f} s, {defects[-1]:6.2f} defects/shot, "
              f"dense {dense_time * 1e6:8.2f} us/shot, sparse {sparse_time * 1e6:8.2f} us/shot",
              flush=True)
    tail = slice(2, None)                      # L >= 7
    print(f"  fitted exponent of time per shot against L, L >= 7: dense "
          f"{_exponent(sizes[tail], dense_times[tail]):.2f}, sparse "
          f"{_exponent(sizes[tail], sparse_times[tail]):.2f}, defects per shot "
          f"{_exponent(sizes[tail], defects[tail]):.2f}")
    print(f"  fitted exponent of sparse time per shot against defects per shot: "
          f"{_exponent(defects[tail], sparse_times[tail]):.2f}")


def _grid(q: int, rows: int, cols: int, rng) -> CompiledUnionFind:
    """Detectors on a rows x cols grid: neighbour edges, boundary edges left and right."""
    edges = []
    for r in range(rows):
        edges += [(r * cols,), (r * cols + cols - 1,)]
        edges += [(r * cols + c, r * cols + c + 1) for c in range(cols - 1)]
        if r + 1 < rows:
            edges += [(r * cols + c, (r + 1) * cols + c) for c in range(cols)]
    return CompiledUnionFind(
        dimension=q, num_detectors=rows * cols, num_observables=1, edge_dets=edges,
        edge_coefs=[tuple(int(v) for v in rng.integers(1, q, size=len(e))) for e in edges],
        edge_obs=rng.integers(0, q, size=(len(edges), 1)), edge_prob=np.full(len(edges), 0.01))


def q_sweep() -> None:
    print("q sweep, 40 x 40 grid of detectors, 20,000 shots, 12 faults per shot at fixed places")
    qs = (3, 5, 17, 257, 65537, 1000003, 2147483629)
    times = []
    for q in qs:
        compiled = _grid(q, 40, 40, np.random.default_rng(5))
        places = np.random.default_rng(6).integers(0, compiled.num_edges, size=(20000, 12))
        powers = np.random.default_rng(7).integers(1, q, size=places.shape)
        vectors = np.zeros((compiled.num_edges, compiled.num_detectors), dtype=np.int64)
        for e, (dets, coefs) in enumerate(zip(compiled.edge_dets, compiled.edge_coefs)):
            vectors[e, list(dets)] = coefs
        det = np.vstack([(powers[i:i + 500, :, None] * vectors[places[i:i + 500]] % q).sum(axis=1) % q
                         for i in range(0, len(places), 500)])
        compiled.decode_shots(det[:50])
        times.append(_best(compiled.decode_shots, det, repeats=3) / len(det))
        print(f"  q={q:>10d}: {times[-1] * 1e6:7.2f} us/shot", flush=True)
    print(f"  fitted exponent of time per shot against q: {_exponent(qs, times):.3f}")
    print(f"  the same for q >= 65537 (greedy descent only): {_exponent(qs[4:], times[4:]):.3f}")


def _above_threshold(q: int, L: int, p: float, shots: int, edges: str = "auto"):
    circuit = NoiseModel.circuit_level(q, p, two_qudit="N2").apply(
        LogicalErrorRate(q, rounds="d").build(surface_code(L, q)))
    dem = DetectorErrorModel.from_circuit(circuit)
    compiled = QuditUnionFindDecoder(edges=edges).compile_decoder_for_dem(dem)
    return compiled, np.asarray(dem.sample(shots, seed=1)[0], dtype=np.int64)


def _peak_rss() -> float:
    """Peak resident memory of this process so far, in MB (Unix only)."""
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def clusters() -> None:
    print("clusters that span the model, q = 3, surface code, circuit-level noise, rounds = d")
    warm, det = _above_threshold(3, 5, 0.05, 20)
    warm.decode_shots(det)                     # JIT compilation of both eliminations
    warm.max_cluster_cells = 1 << 28
    warm.decode_shots(det)
    for p in (0.02, 0.05):
        sizes, times, nodes, entries = [], [], [], []
        for L in (11, 15, 21):
            shots = 40 if L < 21 else 20
            compiled, det = _above_threshold(3, L, p, shots)
            before = _peak_rss()
            start = time.perf_counter()
            predictions = compiled.decode_shots(det)
            seconds = (time.perf_counter() - start) / shots
            grown = _peak_rss() - before
            fill = compiled.last_sparse_fill
            sizes.append(compiled.num_detectors)
            times.append(seconds)
            nodes.append(fill[0])
            entries.append(fill[1])
            line = (f"  p={p} L={L:2d}: {compiled.num_detectors:5d} detectors, "
                    f"{compiled.num_edges:6d} edges, {np.count_nonzero(det) / shots:6.0f} "
                    f"defects/shot, {int(compiled.last_sparse_rows.sum())}/{shots} shots sparse, "
                    f"{seconds * 1e3:8.2f} ms/shot, fill {fill[0]} nodes + {fill[1]} entries = "
                    f"{(28 * fill[0] + 8 * fill[1]) / 2 ** 20:6.2f} MB, peak memory grew "
                    f"{grown:.0f} MB")
            if L <= 15:
                few = det[:4]
                compiled.max_cluster_cells = 1 << 28
                start = time.perf_counter()
                dense = compiled.decode_shots(few)
                dense_seconds = (time.perf_counter() - start) / len(few)
                assert np.array_equal(dense, predictions[:len(few)])
                assert not compiled.last_sparse_rows.any()
                line += f", dense alone {dense_seconds * 1e3:8.2f} ms/shot on {len(few)} shots"
            print(line, flush=True)
        print(f"  p={p}: fitted exponents against the detector count: time per shot "
              f"{_exponent(sizes, times):.2f}, nodes of E {_exponent(sizes, nodes):.2f}, "
              f"entries of R {_exponent(sizes, entries):.2f}")

    print("  q sweep at L = 11, p = 0.05, generator edges, 40 shots")
    qs = (3, 257, 65537, 1000003, 2147483629)
    times = []
    for q in qs:
        compiled, det = _above_threshold(q, 11, 0.05, 40, edges="generators")
        compiled.decode_shots(det[:2])
        times.append(_best(compiled.decode_shots, det, repeats=2) / len(det))
        fill = compiled.last_sparse_fill
        print(f"  q={q:>10d}: {compiled.num_edges:6d} edges, "
              f"{int(compiled.last_sparse_rows.sum())}/40 shots sparse, "
              f"{times[-1] * 1e3:7.2f} ms/shot, fill {fill[0]} nodes + {fill[1]} entries",
              flush=True)
    print(f"  fitted exponent of time per shot against q: {_exponent(qs, times):.3f}")


if __name__ == "__main__":
    parts = {"speedup": speedup, "distance": distance, "q": q_sweep, "clusters": clusters}
    for name in sys.argv[1:] or list(parts):
        parts[name]()
