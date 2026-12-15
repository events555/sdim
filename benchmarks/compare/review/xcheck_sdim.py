"""Review (sdim env): sample with sdim, save detector means/obs rate and syndromes + sdim decoder predictions for xcheck_stim.py."""
import sys
import numpy as np
from circuits import Spec, build, to_stim_text
from adapters.sdim_adapter import to_sdim

out = sys.argv[1]
for tag, spec in {"rot5": Spec("surface", 5, d=2, rotated=True, noise="dep", p=0.005),
                  "rep9": Spec("repetition", 9, d=2, noise="dep", p=0.01),
                  "unrot3": Spec("surface", 3, d=2, rotated=False, noise="dep", p=0.005)}.items():
    from sdim import Program
    from sdim.dem import DetectorErrorModel
    from shepherd.decoder import Decoder
    ir = build(spec)
    c = to_sdim(ir)
    n = 400_000
    np.random.seed(7)
    fd, fo = Program(c).sample_detectors(n, dtype="auto")
    dem = DetectorErrorModel.from_circuit(c)
    dd, do = dem.compile_sampler(99, dtype="auto").sample(n)
    dec = Decoder.create("pymatching").compile_decoder_for_dem(dem)
    pred = np.asarray(dec.decode_shots(dd[:100_000]))
    open(f"{out}_{tag}.txt", "w").write(to_stim_text(ir))
    np.savez(f"{out}_{tag}.npz", fmean=fd.mean(0), fo=fo.mean(0), dmean=dd.mean(0), do=do.mean(0), n=n,
             dets=dd[:100_000], obs=do[:100_000], pred=pred)
    print(tag, "saved", fd.shape, dd.shape, pred.shape, pred.dtype)
