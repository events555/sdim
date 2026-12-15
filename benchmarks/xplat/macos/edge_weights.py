"""Writes the matching edge weights of every fingerprint circuit, one line per decoder.

Usage, from the repository root:
    python benchmarks/xplat/macos/edge_weights.py OUT.txt [q ...]

Each line is `<circuit key>/<decoder>{options} n=<count>` and the weights as float.hex().
They are log((1 - s) / s), the last libm call on a fingerprinted result path
(native/src/dem_edges.cpp, shepherd's _matching_edges.py, pymatching_keppens.py and
pymatching_binarized_qudit_syndromes.py). Comparing a run under a libm that rounds
differently (an LD_PRELOAD shim on Linux, or a Mac) with a plain run shows whether that
libm reaches them. The fingerprints then show whether the predictions depend on them.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import fingerprints as F  # noqa: E402  (benchmarks/fingerprints.py)
from sdim.dem import DetectorErrorModel  # noqa: E402
from shepherd.decoder import Decoder  # noqa: E402


def main(argv):
    qs = [int(a) for a in argv[2:]] or list(F.QS)
    total = 0
    with open(argv[1], "w") as out:
        for q in qs:
            specs = [F.Spec(d=q, **kw) for kw in F.SPECS]
            if q == 2:
                specs.append(F.Spec("surface", 4, d=q, rounds=3, p=0.03))
            for spec in specs:
                try:
                    dem = DetectorErrorModel.from_circuit(F.to_sdim(F.build(spec)))
                except Exception:
                    continue
                for name in Decoder.available():
                    for options in ({}, {"fast": True}) if name == "pymatching" else ({},):
                        key = f"q={q}/{spec.key()}/{name}{options}"
                        try:
                            compiled = Decoder.create(name, **options).compile_decoder_for_dem(dem)
                        except Exception as error:
                            out.write(f"{key} ERR {type(error).__name__}\n")
                            continue
                        weight = getattr(compiled, "edge_weight", None)
                        if weight is None:
                            continue
                        weight = np.asarray(weight, dtype=np.float64)
                        total += weight.size
                        out.write(f"{key} n={weight.size} " + " ".join(float(x).hex() for x in weight) + "\n")
    print("weights", total)


if __name__ == "__main__":
    main(sys.argv)
