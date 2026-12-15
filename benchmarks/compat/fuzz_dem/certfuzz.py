"""
Random-DEM differential for shepherd's certified pymatching path (b12m: sdim's native
decode_tables / decode_coboundary / decode_certify / decode_inverses / decode_presolve against the
numba kernels they replace).

Per seed, one random DEM (chains, grids, random graphs; p from tiny to > 0.5 so weights can be
zero or negative, equal p for ties, parallel edges with other observables, > 64 observables,
q > 2, 3-detector mechanisms) and syndromes (sampled and uniformly random). In one process:

  ref    fresh decoder, tables never built (_BUILD_SCALE huge): PyMatching for every shot
  cert   fresh decoder, tables built at once (_BUILD_SCALE = 0), default kernels
  numba  as cert with every native kernel patched out (as with SDIM_NO_NATIVE)

ref, cert and numba predictions must be equal; cert's and numba's tables and presolve counts
must be identical; `_certify.tables` / `coboundary` on the lifted graph must be identical with
and without the native kernels. One JSON line per seed (hash of ref's predictions) so two envs
(new-native, new-pure) can be compared line by line.

    python -P certfuzz.py SEED_LO:SEED_HI [--time-limit S] > out.jsonl
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import random
import sys
import time
import traceback

import numpy as np

from sdim.dem import DetectorErrorModel, ErrorMechanism
from shepherd.decoder import Decoder
import shepherd.decoders  # noqa: F401
import shepherd.decoders.pymatching_binarized_qudit_syndromes as D
from shepherd.decoders import _certify


@contextlib.contextmanager
def numba_only():
    saved = (_certify._native, D._native_presolve, D._native_certify, D._native_inverses)
    _certify._native = lambda name: None
    D._native_presolve = D._native_certify = D._native_inverses = lambda: None
    try:
        yield
    finally:
        _certify._native, D._native_presolve, D._native_certify, D._native_inverses = saved


@contextlib.contextmanager
def build_scale(x):
    saved = D._BUILD_SCALE
    D._BUILD_SCALE = x
    try:
        yield
    finally:
        D._BUILD_SCALE = saved


def identical(a, b, path="") -> str | None:
    """None when a and b have the same types and values (arrays: dtype, shape, bytes), else where."""
    if type(a) is not type(b):
        return f"{path}: type {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, (tuple, list)):
        if len(a) != len(b):
            return f"{path}: len {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            r = identical(x, y, f"{path}[{i}]")
            if r:
                return r
        return None
    if isinstance(a, np.ndarray):
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            return f"{path}: array {a.dtype}{a.shape} vs {b.dtype}{b.shape}"
        return None
    if isinstance(a, float) and a != a and b != b:
        return None
    if a != b:
        return f"{path}: {a!r} vs {b!r}"
    return None


def prob(r: random.Random, tie: float) -> float:
    k = r.random()
    if k < 0.25:
        return tie
    if k < 0.35:
        return r.choice((0.5, 0.5000001, 0.4999999, 0.6, 0.9, 0.999, 1e-12, 1e-300, 5e-324, 0.0))
    return 10 ** r.uniform(-5, -0.4)


def make_dem(r: random.Random):
    q = r.choice((2, 2, 2, 2, 2, 3, 5, 7))
    kind = r.choice(("chain", "chain", "grid", "random", "random", "parallel"))
    tie = 10 ** r.uniform(-4, -0.5)
    mechs = []
    if kind == "chain":
        nd = r.randrange(1, 30)
        no = 1
        for i in range(nd + 1):
            g = {}
            if i > 0:
                g[i - 1] = 1
            if i < nd:
                g[i] = q - 1 if q > 2 else 1
            if i == 0:
                g[nd] = 1
            mechs.append((prob(r, tie), g))
    elif kind == "grid":
        w, h = r.randrange(1, 7), r.randrange(1, 7)
        nd, no = w * h, r.choice((1, 1, 2))
        for y in range(h):
            for x in range(w):
                a = y * w + x
                for b in ([a + 1] if x + 1 < w else [None]) + ([a + w] if y + 1 < h else []):
                    g = {a: 1}
                    if b is not None:
                        g[b] = r.randrange(1, q)
                    if r.random() < 0.3:
                        g[nd + r.randrange(no)] = r.randrange(1, q)
                    mechs.append((prob(r, tie), g))
    else:
        nd = r.randrange(1, 40)
        no = r.choice((0, 1, 1, 2, 3, 8, 64, 65, 70))
        for _ in range(r.randrange(1, 3 * nd + 3)):
            k = r.choice((1, 2, 2, 2, 3)) if kind == "random" else r.choice((1, 2))
            dets = r.sample(range(nd), min(k, nd))
            g = {t: r.randrange(1, q) for t in dets}
            if no and r.random() < 0.4:
                for o in r.sample(range(no), min(no, r.choice((1, 1, 2)))):
                    g[nd + o] = r.randrange(1, q)
            mechs.append((prob(r, tie), g))
            if kind == "parallel" and r.random() < 0.5:
                g2 = {t: v for t, v in g.items() if t < nd}
                if no:
                    g2[nd + r.randrange(no)] = 1
                mechs.append((prob(r, tie), g2))
    dem = DetectorErrorModel(dimension=q, num_detectors=nd, num_observables=no,
                             mechanisms=[ErrorMechanism(p, [g], f"m{i}") for i, (p, g) in enumerate(mechs)])
    return dem, kind


def syndromes(r: random.Random, dem):
    shots = r.choice((1, 7, 64, 300, 1000, 3000))
    q, nd = dem.dimension, dem.num_detectors
    if r.random() < 0.6:
        try:
            x = np.asarray(dem.sample(shots, seed=r.randrange(2 ** 32))[0], dtype=np.int64)
            return x % q, "sampled"
        except Exception:
            pass
    rr = np.random.default_rng(r.randrange(2 ** 32))
    dens = r.choice((0.01, 0.05, 0.2, 0.5))
    x = (rr.random((shots, nd)) < dens) * rr.integers(1, q, size=(shots, nd))
    return x.astype(np.int64), "uniform"


def outcome(fn):
    try:
        return ("ok", fn())
    except Exception as e:  # noqa: BLE001
        return ("raise", f"{type(e).__name__}: {str(e)[:200]}")


def one(seed: int) -> dict:
    r = random.Random(seed)
    dem, kind = make_dem(r)
    params = r.choice(({}, {}, {}, {"hyperedges": "decompose"}, {"hyperedges": "drop"}, {"matching_passes": 1}))
    x, src = syndromes(r, dem)
    rec = {"seed": seed, "q": dem.dimension, "kind": kind, "nd": dem.num_detectors, "no": dem.num_observables,
           "m": len(dem.mechanisms), "shots": len(x), "src": src, "params": params}

    def run(scale, numba=False):
        ctx = numba_only() if numba else contextlib.nullcontext()
        with ctx, build_scale(scale):
            dec = Decoder.create("pymatching", **params).compile_decoder_for_dem(dem)
            y = np.asarray(dec.decode_shots(x))
            # decode again: the second call reads the tables the first one built
            y2 = np.asarray(dec.decode_shots(x[::-1].copy()))[::-1]
        return dec, y, y2

    ref = outcome(lambda: run(1e300))
    cert = outcome(lambda: run(0))
    nb = outcome(lambda: run(0, numba=True))
    rec["outcomes"] = [ref[0], cert[0], nb[0]]
    bad = []
    if len({o[0] for o in (ref, cert, nb)}) > 1:
        bad.append(f"outcome kinds differ: {[o[0] if o[0] == 'ok' else o[1] for o in (ref, cert, nb)]}")
    elif ref[0] == "raise":
        if not (ref[1] == cert[1] == nb[1]):
            bad.append(f"messages differ: {ref[1]} | {cert[1]} | {nb[1]}")
        rec["h"] = hashlib.sha1(ref[1].encode()).hexdigest()[:16]
    else:
        (dr, yr, yr2), (dc, yc, yc2), (dn, yn, yn2) = ref[1], cert[1], nb[1]
        rec["h"] = hashlib.sha1(yr.tobytes() + str((yr.dtype, yr.shape)).encode()).hexdigest()[:16]
        rec["batch"] = bool(getattr(dc, "_batch", False))
        rec["certified"] = isinstance(getattr(dc, "_certified", None), list)
        for name, y in (("ref-again", yr2), ("cert", yc), ("cert-again", yc2), ("numba", yn), ("numba-again", yn2)):
            d = identical(yr, y, name)
            if d:
                rows = np.flatnonzero((yr != y).reshape(len(yr), -1).any(axis=1)) if yr.shape == y.shape else []
                bad.append(f"predictions {d} rows {list(rows[:5])} of {len(rows)}")
        if rec["certified"] != isinstance(getattr(dn, "_certified", None), list):
            bad.append("certified with native kernels but not numba (or reverse)")
        elif rec["certified"]:
            c, n = dc._certified, dn._certified
            for i, what in ((1, "tables"), (2, "redo-fraction"), (3, "presolve-stats"), (4, "keep")):
                d = identical(c[i], n[i], what)
                if d:
                    bad.append(d)
        # the kernels on the lifted graph, directly
        dr._build_lift()
        g = (dr._num_nodes, dr._edge_u, dr._edge_v, dr.edge_weight, dr.edge_obs, dr.num_observables,
             dr._adj_start, dr._adj_other, dr._adj_edge)
        if dr.num_observables <= 64:
            a = outcome(lambda: (_certify.tables(*g), _certify.coboundary(g[0], g[1], g[2], g[4], g[5], *g[6:])))
            with numba_only():
                b = outcome(lambda: (_certify.tables(*g), _certify.coboundary(g[0], g[1], g[2], g[4], g[5], *g[6:])))
            d = identical(a, b, "tables/coboundary")
            if d:
                bad.append(d)
            rec["tables"] = a[0] if a[0] == "raise" else ("none" if a[1][0] is None else "found")
    if bad:
        rec["bad"] = bad
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds")
    ap.add_argument("--time-limit", type=float, default=1e9)
    args = ap.parse_args()
    lo, hi = (int(v) for v in args.seeds.split(":"))
    t0 = time.time()
    for seed in range(lo, hi):
        if time.time() - t0 > args.time_limit:
            break
        try:
            rec = one(seed)
        except Exception:  # noqa: BLE001
            rec = {"seed": seed, "bad": ["harness: " + traceback.format_exc()[-600:]]}
        print(json.dumps(rec, default=str), flush=True)


if __name__ == "__main__":
    sys.exit(main())
