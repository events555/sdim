"""Round-5 correctness: x5_sample.py TOOL OUTDIR. Writes per-detector value histograms of each tool's samplers.
d=2 cells: sdim(frame, dem), stim(frame, dem), xtim(twirl frame, xdem).  d=3 cells (fresh-ancilla dep1): sdim frame, qq pf."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.join(HERE, "..", "adapters")]
from circuits import Spec, build, to_stim_text, detector_values
tool, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
N = int(os.environ.get("N", 400000))
D2 = {"rot5": Spec("surface", 5, d=2, rotated=True, noise="dep", p=0.005),
      "rep9": Spec("repetition", 9, d=2, noise="dep", p=0.01),
      "unrot3": Spec("surface", 3, d=2, rotated=False, noise="dep", p=0.005),
      "bias3": Spec("surface", 3, d=2, rotated=True, noise="biased", p=0.01)}
D3 = {"rot3d3": Spec("surface", 3, d=3, rotated=True, noise="dep1", p=0.01, fresh_ancillas=True),
      "rep5d3": Spec("repetition", 5, d=3, noise="dep1", p=0.01, fresh_ancillas=True)}

def unpack(x, n):
    return np.unpackbits(np.asarray(x), axis=1, bitorder="little")[:, :n]

def hist(vals, d):
    # per column rate of value v for v in 0..d-1
    return np.stack([(vals == v).mean(0) for v in range(d)])

res = {}
if tool == "sdim":
    from sdim import Program
    from sdim.dem import DetectorErrorModel
    from sdim_adapter import to_sdim
    for tag, spec in {**D2, **D3}.items():
        ir = build(spec); c = to_sdim(ir)
        np.random.seed(11)
        fd, fo = Program(c).sample_detectors(N, dtype="auto")
        res[f"{tag}_frame_det"] = hist(np.asarray(fd), spec.d); res[f"{tag}_frame_obs"] = hist(np.asarray(fo), spec.d)
        if spec.d == 2 or True:
            try:
                dd, do = DetectorErrorModel.from_circuit(c).compile_sampler(99, dtype="auto").sample(N)
                res[f"{tag}_dem_det"] = hist(np.asarray(dd), spec.d); res[f"{tag}_dem_obs"] = hist(np.asarray(do), spec.d)
            except Exception as e:
                print(tag, "dem failed", e)
        if spec.d == 2:
            pd, po = Program(c).sample_detectors(N, dtype="auto", bit_packed=True)
            res[f"{tag}_packed_det"] = hist(unpack(pd, ir.num_detectors), 2)
            res[f"{tag}_packed_obs"] = hist(unpack(po, ir.num_observables), 2)
elif tool == "stim":
    import stim
    for tag, spec in D2.items():
        ir = build(spec); c = stim.Circuit(to_stim_text(ir))
        d, o = c.compile_detector_sampler(seed=5).sample(N, separate_observables=True)
        res[f"{tag}_frame_det"] = hist(d.astype(np.uint8), 2); res[f"{tag}_frame_obs"] = hist(o.astype(np.uint8), 2)
        dd, do, _ = c.detector_error_model().compile_sampler(seed=6).sample(N)
        res[f"{tag}_dem_det"] = hist(dd.astype(np.uint8), 2); res[f"{tag}_dem_obs"] = hist(do.astype(np.uint8), 2)
elif tool == "xtim":
    import xtim
    for tag, spec in D2.items():
        ir = build(spec); text = to_stim_text(ir)
        s = xtim.compile_twirl_sampler(text, selfcheck=0)
        d, o = s.sample(N, seed=3, threads=1)
        res[f"{tag}_frame_det"] = hist(unpack(d, ir.num_detectors), 2); res[f"{tag}_frame_obs"] = hist(unpack(o, ir.num_observables), 2)
        dem = xtim.Circuit(text).detector_error_model_text()
        d, o = xtim.XdemSampler(dem).sample(N, seed=4, threads=1, status=False, compute_cspace=False)[:2]
        res[f"{tag}_dem_det"] = hist(unpack(d, ir.num_detectors), 2); res[f"{tag}_dem_obs"] = hist(unpack(o, ir.num_observables), 2)
elif tool == "qq":
    import quickqudits as qq
    from quickqudits_adapter import to_qq
    for tag, spec in D3.items():
        ir = build(spec); q = to_qq(ir); rng = np.random.default_rng(5)
        n, d = ir.num_qudits, ir.d
        out_ = qq.Tableau(n, d).sample_measurements_noisy_pf(q, N, rng=rng)
        dets, obs = detector_values(ir, out_[:, ir.record_qudit])
        res[f"{tag}_frame_det"] = hist(np.asarray(dets), d); res[f"{tag}_frame_obs"] = hist(np.asarray(obs), d)
np.savez(os.path.join(out, f"{tool}.npz"), **res)
print(tool, "saved", len(res))
