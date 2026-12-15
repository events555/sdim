"""
Bit-for-bit check of sdim's native decoder kernels against shepherd's numba kernels.

sdim._native has C++ ports of `_certify.tables`, `coboundary`, `certify` and `presolve` and of
the decoder's `_inverses` and `_build_lift` (native/src/decode_tables.cpp and decode_presolve.cpp).
This script runs both on the same inputs and requires every output array, scalar and type to be
equal:

  shapes    the tables, certificates and predictions of every decoder benchmarks/compare and
            benchmarks/fingerprints.py build at q = 2, and of the hand-built graphs
  random    random graphs of every kind of shepherd/tests (degenerate ones included), with
            other integer dtypes and strided inputs, and `certify` on random shots of them
  inverses  `_inverses` for many dimensions
  lift      `_build_lift` (`decode_lift` against its NumPy steps) for the decoders of shapes at
            q = 2, 3 and 5, and random edges of every kind and many dimensions, refusals included
  errors    the exceptions (type and message) for invalid input
  presolve  `presolve` on 342,000 shots, fed the native tables

The focused versions of these checks are in shepherd/tests/test_pymatching_batch.py; this one
runs more seeds and shapes. Run it with the installed wheel, not an editable checkout:

    python benchmarks/compat/decode_tables_native.py [--quick] [--stages shapes,random,...]

It stops at the first difference, and exits with 2 when sdim._native lacks the kernels.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(REPO, "shepherd", "tests")]

import test_pymatching_batch as T  # noqa: E402
from shepherd.decoders import _certify  # noqa: E402
from shepherd.decoders import pymatching_binarized_qudit_syndromes as D  # noqa: E402
from shepherd.decoders._certify import presolve  # noqa: E402
from test_pymatching_lift import hand_built, hand_built_faults  # noqa: E402

KERNELS = ("decode_tables", "decode_coboundary", "decode_certify", "decode_inverses", "decode_presolve", "decode_lift")


def native_module():
    from sdim._backend import _native

    module = _native()
    missing = [k for k in KERNELS if not hasattr(module, k)]
    if module is None or missing:
        print(f"sdim._native lacks {missing or KERNELS}: nothing to compare")
        sys.exit(2)
    return module


def compare_shapes(quick: bool):
    """(name, Spec arguments) of the memory circuits of benchmarks/compare at q = 2."""
    for L in (3, 5, 7, 11, 17) if quick else (3, 5, 7, 9, 11, 13, 15, 17):
        yield f"repetition-L{L}-dep", ("repetition", True, L, "dep", 0.01)
        for rotated in (True, False):
            yield f"surface-{'rot' if rotated else 'unrot'}-L{L}-dep", ("surface", rotated, L, "dep", 0.003)
    for L in (3, 5) if quick else (3, 5, 7, 11):
        for noise in ("dep1", "biased"):
            yield f"repetition-L{L}-{noise}", ("repetition", True, L, noise, 0.01)
            for rotated in (True, False):
                yield (f"surface-{'rot' if rotated else 'unrot'}-L{L}-{noise}",
                       ("surface", rotated, L, noise, 0.006))


def fingerprint_models():
    """(name, dem) of the q = 2 shepherd models fingerprints.py decodes."""
    from sdim.dem import DetectorErrorModel
    from shepherd.benchmarking.ler import LogicalErrorRate
    from shepherd.codes.css import repetition_code, surface_code
    from shepherd.noise_model import NoiseModel

    for name, code, noise, rounds in (
            ("shepherd-repetition_L3", repetition_code(3, 2), NoiseModel.circuit_level(2, 0.01), 2),
            ("shepherd-surface_L3", surface_code(3, 2), NoiseModel.circuit_level(2, 0.01), 2),
            ("shepherd-surface_L4_ties", surface_code(4, 2), NoiseModel.circuit_level(2, 0.03, two_qudit="N2"), 3)):
        yield name, DetectorErrorModel.from_circuit(noise.apply(LogicalErrorRate(2, rounds=rounds).build(code)))


def graph_of(compiled) -> tuple:
    compiled._build_lift()
    return (compiled._num_nodes, compiled._edge_u, compiled._edge_v, compiled.edge_weight, compiled.edge_obs,
            compiled.num_observables, compiled._adj_start, compiled._adj_other, compiled._adj_edge)


def check_certify(found, shot_sets, where: str) -> int:
    """`certify` against `decode_certify` on each (words, weights), with and without every node
    a tie; the number of shots compared."""
    count = 0
    for words, weights in shot_sets:
        for tied in (False, True):
            ok, again = T.certify_both(found, words, weights, native_module().decode_certify, tied)
            T.assert_identical(ok, again, f"{where} certify tied={tied}")
            count += len(ok)
    return count


def predictions(make, detections: np.ndarray, numba: bool) -> np.ndarray:
    """The predictions of a fresh decoder from `make()`, with numba's kernels or sdim's."""
    with T.numba_kernels() if numba else contextlib.nullcontext():
        return np.asarray(make().decode_shots(detections))


def stage_shapes(quick: bool) -> None:
    rng = np.random.default_rng(11)
    cases = []
    for name, (family, rotated, L, noise, p) in compare_shapes(quick):
        cases.append((name, lambda a=(family, rotated, L, 2, noise, p): T.compare_decoder(*a)))
    for name, dem in fingerprint_models():
        cases.append((name, lambda dem=dem: (D.MatchingDecoder(matching_passes=T.PASSES)
                                             .compile_decoder_for_dem(dem), dem)))
    for seed in (4,) if quick else (1, 2, 3, 4, 5, 6):
        for code in ("repetition", "surface"):
            cases.append((f"hand-{code}-s{seed}", lambda c=code, s=seed: (hand_built(c, 2, seed=s), None)))
    for name, make in cases:
        began = time.perf_counter()
        compiled, dem = make()
        graph = graph_of(compiled)
        native, numba = T.native_and_numba_tables(graph)
        T.assert_identical(native, numba, name)
        found = native[0]
        if dem is None:
            detections = (hand_built_faults(compiled, 3000, seed=5) % 2).astype(np.uint8)
            matchable = detections[detections[:, -3:].sum(axis=1) % 2 == 0]
        else:
            detections = np.asarray(dem.sample(3000, seed=int(rng.integers(1 << 30)))[0], dtype=np.uint8)
            dense = (rng.random((1000, detections.shape[1])) < 0.05).astype(np.uint8)
            detections = matchable = np.concatenate([detections, dense])
        shots = 0
        if found is not None:
            shot_sets = [T.pymatching_certify_shots(compiled, matchable),
                         T.synthetic_certify_shots(found, 1000, int(rng.integers(1 << 30)))]
            shots = check_certify(found, shot_sets, name)
        ours = predictions(lambda: make()[0], detections, False)
        theirs = predictions(lambda: make()[0], detections, True)
        T.assert_identical(ours, theirs, f"{name} predictions")
        print(f"shapes {name}: n={graph[0]} edges={len(graph[1])} coboundary={native[1]} "
              f"tables={'none' if found is None else 'yes'} certify={shots} shots "
              f"predictions={len(detections)} shots, {time.perf_counter() - began:.1f} s", flush=True)


def variants(graph: tuple) -> list[tuple]:
    """The same graph with other dtypes, and with strided arrays."""
    n, eu, ev, w, obs, no, a0, a1, a2 = graph

    def strided(a):
        return np.repeat(a, 2, axis=0)[::2]

    return [(np.int64(n), eu.astype(np.int32), ev.astype(np.int32), w, obs.astype(np.int8), no, a0, a1, a2),
            (n, strided(eu), strided(ev), strided(w), strided(obs), no, strided(a0), strided(a1), strided(a2)),
            (n, eu, ev, w.astype(np.float32), obs % 2 == 1, no, a0, a1, a2)]


def tables_outcome(graph: tuple):
    """`tables` and `coboundary` of a graph, or the type of the exception they raise."""
    try:
        with np.errstate(all="ignore"):
            return _certify.tables(*graph), _certify.coboundary(*graph[:3], *graph[4:])
    except Exception as error:      # noqa: BLE001 - the type is what is compared
        return type(error).__name__


def stage_random(quick: bool) -> None:
    seeds = 40 if quick else 400
    certify = native_module().decode_certify
    for kind in T.GRAPH_KINDS:
        began = time.perf_counter()
        made = shots = 0
        for seed in range(seeds):
            graph = T.random_graph(kind, 1000 + seed)
            native, numba = T.native_and_numba_tables(graph)
            T.assert_identical(native, numba, f"{kind} seed {seed}")
            if seed % 10 == 0:
                for i, other in enumerate(variants(graph)):
                    a, b = T.native_and_numba_tables(other)
                    T.assert_identical(a, b, f"{kind} seed {seed} variant {i}")
                    if i < 2:
                        T.assert_identical(a, native, f"{kind} seed {seed} variant {i} against the original")
                if graph[5] <= 64 and seed % 40 == 0:
                    narrow = graph[:6] + tuple(a.astype(np.int32) for a in graph[6:])
                    ours = tables_outcome(narrow)
                    with T.numba_kernels():
                        theirs = tables_outcome(narrow)
                    if isinstance(ours, str) or isinstance(theirs, str):
                        assert ours == theirs, (kind, seed, ours, theirs)
                    else:
                        T.assert_identical(ours, theirs, f"{kind} seed {seed} int32 adjacency")
            found = native[0]
            if found is None:
                continue
            made += 1
            words, weights = T.synthetic_certify_shots(found, 100, seed)
            shots += check_certify(found, [(words, weights)], f"{kind} seed {seed}")
            if seed % 10 == 0:
                wide = np.zeros((len(words), 2 * words.shape[1]), dtype=np.uint64)
                wide[:, ::2] = words
                for tied in (False, True):
                    ok, again = T.certify_both(found, wide[:, ::2], np.repeat(weights, 2)[::2], certify, tied)
                    T.assert_identical(ok, again, f"{kind} seed {seed} strided certify")
        print(f"random {kind}: {seeds} graphs, {made} with tables, certify={shots} shots, "
              f"{time.perf_counter() - began:.1f} s", flush=True)


def stage_inverses(quick: bool) -> None:
    rng = np.random.default_rng(5)
    ds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 17, 25, 27, 31, 32, 64, 97, 255, 256, 257, 65537, 1000003,
          2147483629, 2 ** 31, 2 ** 31 - 1, 2 ** 32, 2 ** 40 + 15, 2 ** 61 - 1, 2 ** 62, 2 ** 62 + 6,
          2 ** 63 - 25, 2 ** 63 - 1]
    ds += [int(x) for x in rng.integers(2, 1 << 20, size=10 if quick else 60)]
    ds += [int(x) for x in rng.integers(1 << 20, 2 ** 63 - 1, size=10 if quick else 60)]
    native = native_module().decode_inverses
    for d in ds:
        values = np.concatenate([np.arange(min(d, 4096)), rng.integers(0, d, size=2000),
                                 rng.integers(-2 ** 63, 2 ** 63 - 1, size=2000, endpoint=True),
                                 [-1, -d + 1, 2 ** 63 - 1, -2 ** 63, 0, d - 1]]).astype(np.int64)
        T.assert_identical(native(values, d), D._inverses(values, d), f"inverses d={d}")
        T.assert_identical(D._inverses_of(values, d), D._inverses(values, d), f"_inverses_of d={d}")
    for values in (np.zeros(0, dtype=np.int64), np.arange(10, dtype=np.int64)[::2]):
        T.assert_identical(D._inverses_of(values, 7), D._inverses(values, 7), "_inverses_of edge cases")
    print(f"inverses: {len(ds)} dimensions equal", flush=True)


def stage_lift(quick: bool) -> None:
    began = time.perf_counter()
    cases = []
    for name, (family, rotated, L, noise, p) in compare_shapes(quick):
        for q in (2, 3, 5) if L <= 7 else (2,):
            cases.append((f"{name}-q{q}", lambda a=(family, rotated, L, q, noise, p): T.compare_decoder(*a)[0]))
    for name, dem in fingerprint_models():
        cases.append((name, lambda dem=dem: D.MatchingDecoder(matching_passes=T.PASSES).compile_decoder_for_dem(dem)))
    for seed in (4,) if quick else (1, 2, 3, 4, 5, 6):
        for code in ("repetition", "surface"):
            for q in (2, 3, 5):
                cases.append((f"hand-{code}-q{q}-s{seed}", lambda c=code, q=q, s=seed: hand_built(c, q, seed=s)))
    for name, make in cases:
        native, numpy, used = T.lift_outcomes(make())
        T.assert_identical(native, numpy, name)
        assert used, name
    print(f"lift: {len(cases)} decoders equal, {time.perf_counter() - began:.1f} s", flush=True)
    began = time.perf_counter()
    ds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 97, 1023, 1024, 1025, 65537, 2 ** 31 - 1, 2 ** 61 - 1, 2 ** 62 + 6,
          2 ** 63 - 1]
    seeds = 10 if quick else 100
    for kind in T.LIFT_KINDS:
        for d in ds:
            for seed in range(seeds):
                native, numpy, used = T.lift_outcomes(T.random_lift(kind, d, 7919 * seed + d % 7919))
                T.assert_identical(native, numpy, f"lift {kind} d={d} seed {seed}")
                assert used, (kind, d, seed)
    T.test_native_lift_refuses_and_skips_as_numpy_does()
    print(f"lift: {len(T.LIFT_KINDS) * len(ds) * seeds} random edge sets equal, refusals and skips as NumPy's, "
          f"{time.perf_counter() - began:.1f} s", flush=True)


def outcome(call):
    try:
        with np.errstate(all="ignore"):
            call()
    except Exception as error:      # noqa: BLE001 - the type and message are what is compared
        return type(error).__name__, str(error)
    return None


def stage_errors(quick: bool) -> None:
    del quick
    n, eu, ev, w, obs, no, a0, a1, a2 = T.random_graph("random", 7)
    cases = {
        "negative n": (-1, eu[:0], ev[:0], w[:0], obs[:0], no, np.zeros(1, np.int64), a1[:0], a2[:0]),
        "short edge_obs": (n, eu, ev, w, obs[:-1], no, a0, a1, a2),
        "float edges": (n, eu + 0.5, ev, w, obs, no, a0, a1, a2),
        "string n": ("x", eu, ev, w, obs, no, a0, a1, a2),
        "2-D weights": (n, eu, ev, w[:, None], obs, no, a0, a1, a2),
        "int32 adjacency": (n, eu, ev, w, obs, no, a0.astype(np.int32), a1.astype(np.int32), a2.astype(np.int32)),
    }
    for name, args in cases.items():
        native = (outcome(lambda: _certify.tables(*args)),
                  outcome(lambda: _certify.coboundary(*args[:3], *args[4:])))
        with T.numba_kernels():
            numba = (outcome(lambda: _certify.tables(*args)),
                     outcome(lambda: _certify.coboundary(*args[:3], *args[4:])))
        assert native == numba, (name, native, numba)
        print(f"errors {name}: {[x and (x[0], x[1].splitlines()[0]) for x in native]}", flush=True)


def syndromes(compiled, dem, rng, shots: int) -> np.ndarray:
    nd = compiled.num_detectors
    parts = []
    if dem is not None:
        for _ in range(3):
            parts.append(np.asarray(dem.sample(shots // 3, seed=int(rng.integers(1 << 30)))[0], dtype=np.uint8))
    for density in (0.002, 0.01, 0.03, 0.08, 0.3):
        parts.append((rng.random((shots // 5, nd)) < density).astype(np.uint8))
    out = np.concatenate(parts)
    return out[rng.permutation(len(out))]


def presolve_case(name: str, compiled, dem, seed: int, shots: int) -> int:
    """`presolve` against `decode_presolve` on the tables `_masks_and_tables` builds (natively)."""
    rng = np.random.default_rng(seed)
    found = D._masks_and_tables(compiled)
    if not found:
        print(f"presolve {name}: no tables", flush=True)
        return 0
    _, t, _, _, keep = found
    n, scale, head, wide, shift, ball_ptr, ball_node, ball_dist, radius, cycle, p, to_boundary, ties = t
    no = compiled.num_observables
    width = keep.shape[0]
    pw = (width + 7) // 8
    det = syndromes(compiled, dem, rng, shots)
    if dem is None:
        det = np.concatenate([det, (hand_built_faults(compiled, shots, seed=seed) % 2).astype(np.uint8)])
    stats_a = np.zeros((33, 3), dtype=np.int64)
    stats_b = np.zeros((33, 3), dtype=np.int64)
    if seed % 2:
        stats_a[:] = rng.integers(0, 64, size=(33, 3))
        stats_a[:, 0] += 32
        stats_b[:] = stats_a
    total = solved = 0
    native = native_module().decode_presolve
    for start in range(0, len(det), 997):
        block = det[start:start + 997]
        s = len(block)
        pad = 3 if (start // 997) % 2 else 0          # strided rows half the time
        buf = np.zeros((s, 8 * (width + pad)), dtype=np.uint8)
        buf[:, :min(block.shape[1], 8 * width)] = block[:, :8 * width]
        src = buf.view(np.uint64)[:, :width + pad] if pad else buf.view(np.uint64)
        pa = np.full((s, pw + 1), 77, dtype=np.uint64)
        pb = pa.copy()
        oa = np.zeros((s, no), dtype=np.int64)
        ob = oa.copy()
        ra = np.full(s, -5, dtype=np.int64)
        rb = ra.copy()
        la = presolve(src, keep, pa, head, wide, shift, ball_ptr, ball_node, ball_dist, radius, cycle, p,
                      to_boundary, oa, ra, stats_a)
        lb = native(src, keep, pb, wide, shift, ball_ptr, ball_node, ball_dist, radius, int(cycle), p,
                    to_boundary, ob, rb, stats_b)
        assert la == lb, (name, la, lb)
        assert np.array_equal(ra[:la], rb[:lb]), name
        assert np.array_equal(oa, ob), name
        assert np.array_equal(pa[:la], pb[:lb]), name
        assert np.array_equal(stats_a, stats_b), name
        total += s
        solved += s - la
    print(f"presolve {name}: {total} shots, {solved} presolved, coboundary={bool(cycle >= _certify._INF)}",
          flush=True)
    return total


def stage_presolve(quick: bool) -> None:
    assert _certify._native("decode_tables") is not None, "the tables would not be native"
    grand = 0
    for seed in (1,) if quick else (1, 2, 3):
        for family, rotated, L, noise, p in [
                ("repetition", True, 3, "dep", 0.01), ("repetition", True, 11, "dep", 0.01),
                ("surface", True, 3, "dep", 0.01), ("surface", True, 5, "dep", 0.006),
                ("surface", True, 5, "dep1", 0.006), ("surface", False, 5, "dep", 0.004),
                ("surface", True, 11, "dep", 0.003), ("surface", False, 11, "dep", 0.002),
                ("surface", True, 17, "dep", 0.001), ("surface", False, 17, "dep", 0.001)]:
            if quick and L == 17 and not rotated:
                continue
            compiled, dem = T.compare_decoder(family, rotated, L, 2, noise, p)
            name = f"{family}-{'rot' if rotated else 'unrot'}-L{L}-{noise}-s{seed}"
            grand += presolve_case(name, compiled, dem, seed, 3000 if L >= 11 else 6000)
        for code in ("repetition", "surface"):
            grand += presolve_case(f"hand-{code}-s{seed}", hand_built(code, 2, seed=seed), None, seed, 6000)
    print(f"presolve: {grand} shots equal", flush=True)


STAGES = {"shapes": stage_shapes, "random": stage_random, "inverses": stage_inverses, "lift": stage_lift,
          "errors": stage_errors, "presolve": stage_presolve}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--quick", action="store_true", help="fewer seeds and shapes")
    parser.add_argument("--stages", default=",".join(STAGES), help="comma-separated subset of " + ",".join(STAGES))
    args = parser.parse_args()
    module = native_module()
    import sdim
    import shepherd
    print(f"sdim {sdim.__file__}\nshepherd {shepherd.__file__}\nnative {module.__file__}", flush=True)
    began = time.time()
    for stage in args.stages.split(","):
        STAGES[stage](args.quick)
    print(f"ALL EQUAL in {time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
