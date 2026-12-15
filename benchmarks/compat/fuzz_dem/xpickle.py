"""
Cross-version pickles of compiled decoders (B2-1 regression check): `dump` in one interpreter
(OLD) compiles pymatching / pymatching_keppens / union_find decoders for random DEMs, decodes
random syndromes and writes the pickles and predictions; `load` in another (NEW, native or pure)
unpickles them, decodes the same syndromes and compares with the stored predictions and with a
decoder compiled there.

    OLD/bin/python -P xpickle.py dump FILE SEEDS     NEW/bin/python -P xpickle.py load FILE
"""

from __future__ import annotations

import pickle
import random
import sys
import traceback

import numpy as np

from sdim.dem import DetectorErrorModel, ErrorMechanism
from shepherd.decoder import Decoder
import shepherd.decoders  # noqa: F401

DECODERS = ("pymatching", "pymatching_keppens", "union_find")


def make(seed):
    r = random.Random(seed)
    q = r.choice((2, 2, 3, 5, 7))
    nd = r.randrange(2, 25)
    no = r.choice((1, 1, 2, 3))
    mechs = []
    for i in range(nd + 1):                     # a chain, so every detector can be matched
        g = {}
        if i > 0:
            g[i - 1] = 1
        if i < nd:
            g[i] = q - 1 if q > 2 else 1
        if i in (0, nd):
            g[nd + r.randrange(no)] = 1
        mechs.append((10 ** r.uniform(-4, -1), g))
    for _ in range(r.randrange(0, nd)):
        a, b = r.sample(range(nd), 2)
        g = {a: 1, b: r.randrange(1, q)}
        if r.random() < 0.3:
            g[nd + r.randrange(no)] = r.randrange(1, q)
        mechs.append((10 ** r.uniform(-4, -1), g))
    dem = DetectorErrorModel(dimension=q, num_detectors=nd, num_observables=no,
                             mechanisms=[ErrorMechanism(p, [g], f"m{i}") for i, (p, g) in enumerate(mechs)])
    rr = np.random.default_rng(seed)
    x = ((rr.random((200, nd)) < 0.1) * rr.integers(1, q, size=(200, nd))).astype(np.int64)
    return dem, x


def main():
    mode, path = sys.argv[1], sys.argv[2]
    if mode == "dump":
        lo, hi = (int(v) for v in sys.argv[3].split(":"))
        out = []
        for seed in range(lo, hi):
            dem, x = make(seed)
            for name in DECODERS:
                try:
                    dec = Decoder.create(name).compile_decoder_for_dem(dem)
                    y = np.asarray(dec.decode_shots(x))
                    out.append((seed, name, pickle.dumps(dec), y))
                except Exception as e:  # noqa: BLE001
                    out.append((seed, name, None, f"{type(e).__name__}: {e}"))
        with open(path, "wb") as f:
            pickle.dump(out, f)
        print("dumped", len(out))
        return 0
    with open(path, "rb") as f:
        items = pickle.load(f)
    bad = ok = skipped = 0
    for seed, name, blob, y in items:
        if blob is None:
            skipped += 1
            continue
        dem, x = make(seed)
        try:
            dec = pickle.loads(blob)
            y_old_pickle = np.asarray(dec.decode_shots(x))
            y_fresh = np.asarray(Decoder.create(name).compile_decoder_for_dem(dem).decode_shots(x))
        except Exception:  # noqa: BLE001
            bad += 1
            print("BAD", seed, name, traceback.format_exc()[-500:])
            continue
        if y_old_pickle.tobytes() != y.tobytes() or y_old_pickle.dtype != y.dtype or y_old_pickle.shape != y.shape:
            bad += 1
            print("BAD", seed, name, "OLD pickle decodes differently in this interpreter")
        elif y_fresh.tobytes() != y.tobytes():
            bad += 1
            print("BAD", seed, name, "fresh compile here decodes differently from OLD")
        else:
            ok += 1
    print(f"load: ok {ok} bad {bad} skipped(dump raised) {skipped}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
