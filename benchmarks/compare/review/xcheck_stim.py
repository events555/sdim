"""Review (stim env): compare sdim's samples/decoder to stim on the same circuits (files from xcheck_sdim.py)."""
import sys
import numpy as np
import stim, pymatching
out = sys.argv[1]
for tag in ("rot5", "rep9", "unrot3"):
    z = np.load(f"{out}_{tag}.npz")
    c = stim.Circuit(open(f"{out}_{tag}.txt").read())
    n = int(z["n"])
    d, o = c.compile_detector_sampler(seed=5).sample(n, separate_observables=True)
    def zs(p1, p2):
        p = (p1 + p2) / 2
        se = np.sqrt(np.maximum(p * (1 - p) * 2 / n, 1e-30))
        return (p1 - p2) / se
    for name, key in (("sdim frame vs stim frame", "fmean"), ("sdim DEM vs stim frame", "dmean")):
        zz = zs(z[key], d.mean(0))
        print(f"{tag} {name}: dets={len(zz)} max|z|={abs(zz).max():.2f} (Bonferroni thr ~{3.3+0.4*np.log10(len(zz)):.1f})")
    key = "fo" ; print(f"{tag} observable rate sdim frame {z['fo'][0]:.5f} DEM {z['do'][0]:.5f} stim {o.mean():.5f}")
    # decoder on identical syndromes
    dem = c.detector_error_model(decompose_errors=True)
    m = pymatching.Matching.from_detector_error_model(dem)
    dets = z["dets"].astype(np.uint8)
    ps = m.decode_batch(dets)
    pred = z["pred"].astype(np.uint8)
    obs = z["obs"].astype(np.uint8)
    dis = np.any(ps != pred, axis=1)
    fail_s = np.any(pred != obs, axis=1).sum(); fail_t = np.any(ps != obs, axis=1).sum()
    print(f"{tag} decoders on identical syndromes: shots={len(dets)} predictions differ on {dis.sum()} shots; "
          f"failures shepherd {fail_s}, stim-graph pymatching {fail_t}; stim-graph edges {m.num_edges}, nodes {m.num_nodes}")
