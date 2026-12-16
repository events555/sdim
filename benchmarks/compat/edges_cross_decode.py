"""
Audit (WP7 Part A): checks 43ab3c2's claim that shepherd's decoders of before (daa2041) give the new
digests of shepherd/tests/test_edges.py::_NO_TABLE_PREDICTIONS on the shots of the new DEM stream.

    NEW/bin/python -P edges_cross_decode.py NEW_CHECKOUT/shepherd/tests save shots.npy
    OLD/bin/python -P edges_cross_decode.py OLD_CHECKOUT/shepherd/tests decode shots.npy

Each side prints, per decoder, the digest on its own shots and on the other side's shots.
"""
import sys, hashlib, numpy as np, importlib
sys.path.insert(0, sys.argv[1])
te = importlib.import_module("test_edges")
Decoder = te.Decoder
dem = te._dem(3, p=0.01)
mode, path = sys.argv[2], sys.argv[3]
own, _ = dem.sample(500, seed=7)
own = np.asarray(own)
if mode == "save":
    np.save(path, own)
shots = {"own": own, "other": np.load(path)}
print("dem lines", len(dem.mechanisms), "text sha", hashlib.sha256(str(dem).encode()).hexdigest()[:12])
for (name, edges), want in sorted(te._NO_TABLE_PREDICTIONS.items(), key=str):
    decoder = Decoder.create(name) if edges is None else Decoder.create(name, edges=edges)
    compiled = decoder.compile_decoder_for_dem(dem)
    res = {}
    for k, det in shots.items():
        pred = np.ascontiguousarray(np.asarray(compiled.decode_shots(det), dtype=np.int64))
        res[k] = hashlib.sha256(pred.tobytes()).hexdigest()[:16]
    print(name, edges, "expected", want, res)
