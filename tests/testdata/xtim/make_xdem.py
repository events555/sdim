"""
Writes the xdem test data for tests/test_magic_xdem_q2.py: xtim's xdem files of small circuits and xtim's
laws of random sets of their lines.

Run it with xtim's python (xtim 4.4.0, commit 112136dcacde6f0d49e66dfce5e0a5c27a25f0f0), with stim on the path:

    PYTHONPATH=/root/xtim-extra /root/venv-xtim/bin/python tests/testdata/xtim/make_xdem.py /path/to/xtim

The circuits are xtim's 17 examples/xdem/*.stim (xtim is MIT licensed, copyright its authors; see
NOTICE.md next to this script). For each, xdem/<name>.stim is the circuit, xdem/<name>.xdem the file xtim writes
for it, and xdem_laws.json holds, per file, xtim's `XdemSampler.law` of single lines and of random sets of
2 to 6 lines (repeats allowed) with a random post-selection mask. Offsets and coins are bitsets over the
detectors then the observables, written as hex integers (bit j is readout column j).

xdem_reader.json holds xtim's verdict on the texts of READER_CASES: its refusal text, or for a text it
reads, its numbers of detectors, observables and lines, and the law of each line and of all lines.
xdem_provenance.json holds, for the circuits of PROVENANCE and MIXED_CHANNELS, xtim's file with
provenance=True, and for three of them xtim's read_provenance of it.
"""
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import xtim
from xtim.xdem import read_provenance

H = "xdem 1 detectors 2 observables 0 gauge 1 hidden 0 tc"
G = "xdem 1 detectors 2 observables 1 gauge 2 hidden 1 tc"
AX = "axis Q0 img D0 gauge g0\naxis Q1 img D1 gauge g1\n"
READER_CASES = [
    # the header rank, and an x field that is no operator
    f"{H} 1\naxis Q0 img D0 gauge g0\naxis Q1 img D1 gauge g0\nerror(0.1) x Q0 Q1 rot +Q0 +Q1\n",
    f"{H} 2\naxis Q0 img D0 D1 gauge g0\naxis Q1 img D0 D1 gauge g0\nerror(0.1) x Q0\nerror(0.1) x Q0 Q1 rot +Q0 +Q1\n",
    f"{G} 1\naxis Q0 img D0 gauge g0 hidden h0\naxis Q1 img D1 gauge g1\naxis Q2 img D0 gauge g0\nerror(0.1) x Q2\n",
    # non-canonical spellings
    f"{G} 1\n{AX}error(0.1) D0 x Q1 Q0 rot +Q0\n",
    f"{G} 1\n{AX}error(0.1) D0 x Q0 Q0 Q1 rot +Q0\n",
    f"{G} 0\naxis Q0 img D0 D0 D1 gauge g0\n",
    f"{G} 0\naxis Q0 img D1 D0 gauge g0\n",
    f"{G} 1\n{AX}error(0.1) D0 rot +Q0 x Q0\n",
    f"{G} 1\n{AX}error(0.1) D0  x Q0\n",
    f"{G} 1\n{AX}error(0.1) D0\tx Q0\n",
    f"{G} 1\n{AX}error(0.1) D0 x Q0 \n",
    f"{G} 1\n{AX}error(0.1) D01 x Q0\n",
    f"{G} 1\n{AX}error(0.1) D0 x\n",
    f"{G} 1\n{AX}ERROR(0.1) D0 x Q0\n",
    f"{G} 1\n{AX}error[t](0.1) D0\n",
    f"{G} 0\naxis Q0 sign - sign - img D0 gauge g0\n",
    # the header, the axes and the lines
    "xdem 2 detectors 1 observables 0 gauge 0 hidden 0 tc 0\n",
    "xdem 1 detectors 1 observables 0 gauge 0 hidden 0\n",
    f"{G} 0\naxis Q1 img D0 gauge g0\n",
    f"{G} 0\naxis Q0 img D0 gauge g2\n",
    f"{G} 0\naxis Q0 img D0 hidden h1\n",
    f"{G} 0\naxis Q0\n",
    f"{G} 2\n{AX}error(0.1) D0\n",
    f"{G} 1\n{AX}error(0.1) D0 x Q2\n",
    f"{G} 1\n{AX}error(0.1) D0 rot Q0\n",
    f"{G} 1\n{AX}error(0.1) D2\n",
    f"{G} 1\n{AX}error(1.5) D0\n",
    f"{G} 1\n{AX}error(0.1) ^ D0\n",
    f"{G} 1\nerror(0.1) D0\n{AX}",
    f"{G} 0\n{AX}detector D2\n",
    f"{G} 0\n{AX}logical_observable(1) L0\n",
    f"{G} 0\n{AX}frobnicate D0\n",
    f"{G} 0\n{AX}}}\n",
    f"{G} 0\n{AX}repeat 2 {{\nerror(0.1) D0\n",
    f"error(0.1) D0\n{G} 0\n",
    "error(0.1) D0 x Q0\n",
    # what xdem.md section 2 allows in an extended file, and Stim's DEM spellings
    f"{G} 4\n{AX}error(0.1) D0 x Q0 Q1 rot +Q0\nshift_detectors 1\nerror(0.2) D0\ndetector(1, 0) D0\n"
    "logical_observable L0\nshift_detectors(0, 1) 0\nrepeat 2 {\nerror(0.05) L0\n}\n",
    f"{G} 2\n{AX}error(0.1) D1 D0 D1 L0 x Q0 rot +Q0\nerror(0.2) D0 ^ D1\n",
    "error[clifford:f0](0.1) D0 D1\nerror(0.2) D1 L0\nerror(0.3) d2 ^ D0 D2\n",
    "error(0.1) D0\nshift_detectors(0, 1) 1\ndetector(1, 0) D0\nrepeat 2 {\nerror(0.2) D0\nshift_detectors 1\n}\n",
    f"# a comment\n\n{G} 1 # the header\n{AX}error(0.25) D0 L0 x Q0 Q1 rot +Q0 -Q1  # a line\n",
]


# The circuits whose provenance is stored: examples without FEEDBACK, and a circuit with every kind of channel:
# a depolarizing channel and a DEPOLARIZE2 whose alternatives differ on a gauge row, a Pauli channel with an
# absorbed row, and a noisy measurement (a readout flip).
PROVENANCE = ["ccz_toy", "ccz_toy_obs", "ch_cultivation", "cultivation_d3_faithful", "cultivation_d3_rate", "ex422_obs",
              "rm15rep", "tdag_cycle", "toy2obs"]
MIXED_CHANNELS = ("RX 0\nR 1\nT 0\nDEPOLARIZE1(0.1) 0\nPAULI_CHANNEL_1(0.1, 0.05, 0.03) 1\nDEPOLARIZE2(0.05) 0 1\n"
                  "T_DAG 0\nCX 0 1\nCX 0 1\nMX(0.05) 0\nM 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n")


def _hex(bits) -> str:
    return hex(sum(1 << j for j, b in enumerate(np.asarray(bits, dtype=int).ravel().tolist()) if b))


def _law(law, n):
    return {"offset": _hex(law.offset), "coins": [_hex(row) for row in np.asarray(law.coins, dtype=int).reshape(-1, n)]}


def main(xtim_root):
    here = Path(__file__).parent / "xdem"
    here.mkdir(exist_ok=True)
    laws = {"xtim": xtim.__version__, "files": {}}
    names = sorted(p.stem for p in (Path(xtim_root) / "examples" / "xdem").glob("*.stim"))
    for name in names:
        circuit = (Path(xtim_root) / "examples" / "xdem" / f"{name}.stim").read_text()
        text = xtim.Circuit(circuit).detector_error_model_text(format="xdem")
        (here / f"{name}.stim").write_text(circuit)
        (here / f"{name}.xdem").write_text(text)
        s = xtim.XdemSampler(text)
        rng = random.Random(7)
        n, nd = s.num_lines, s.num_detectors
        sets = [[i] for i in range(min(n, 40))]
        sets += [[rng.randrange(n) for _ in range(rng.randint(2, 6))] for _ in range(60)]
        out = []
        for ls in sets:
            mask = [rng.random() < 0.5 for _ in range(nd)]
            law = s.law(ls, postselect=np.array(mask, dtype=bool))
            out.append({"lines": ls, "mask": mask, **_law(law, len(law.offset)),
                        "acceptance": float(law.acceptance),
                        "marginals": [None if x != x else float(x) for x in law.observable_marginals],
                        "all_zero": None if law.p_observables_all_zero != law.p_observables_all_zero
                        else float(law.p_observables_all_zero)})
        laws["files"][name] = out
    (Path(__file__).parent / "xdem_laws.json").write_text(json.dumps(laws) + "\n")
    cases = []
    for text in READER_CASES:
        try:
            s = xtim.XdemSampler(text)
        except Exception as e:   # xtim's XdemFileError
            cases.append({"text": text, "refusal": str(e)})
            continue
        n = s.num_detectors + s.num_observables
        cases.append({"text": text, "detectors": s.num_detectors, "observables": s.num_observables,
                      "lines": s.num_lines, "laws": [_law(s.law([i]), n) for i in range(s.num_lines)],
                      "all": _law(s.law(list(range(s.num_lines))), n)})
    (Path(__file__).parent / "xdem_reader.json").write_text(json.dumps({"xtim": xtim.__version__, "cases": cases},
                                                                       indent=1) + "\n")
    prov = {}
    circuits = {name: (Path(xtim_root) / "examples" / "xdem" / f"{name}.stim").read_text() for name in PROVENANCE}
    circuits["mixed_channels"] = MIXED_CHANNELS
    for name, circuit in circuits.items():
        text = xtim.Circuit(circuit).detector_error_model_text(format="xdem", provenance=True)
        got = read_provenance(text)
        prov[name] = {"circuit": circuit, "text": text}
        if name in ("ex422_obs", "toy2obs", "rm15rep"):   # xtim's own reading, for read_provenance
            prov[name]["provenance"] = [[k, [dict(loc, qubits=list(loc["qubits"])) for loc in v]] for k, v in got.items()]
    (Path(__file__).parent / "xdem_provenance.json").write_text(json.dumps({"xtim": xtim.__version__,
                                                                            "files": prov}) + "\n")
    print("wrote", len(names), "files,", len(cases), "reader cases and", len(prov), "provenance texts")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/root/xtim-src")
