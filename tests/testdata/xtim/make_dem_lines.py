"""
Writes dem_lines.json: xtim's DEM texts of small circuits with Clifford faults, for tests/test_magic_dem_lines.py.

Run it with xtim's python (xtim 4.4.0, commit 112136dcacde6f0d49e66dfce5e0a5c27a25f0f0), with stim on the path:

    PYTHONPATH=/root/xtim-extra /root/venv-xtim/bin/python tests/testdata/xtim/make_dem_lines.py

"synthetic" holds circuits whose only noise is Clifford faults. For each, the laws of its records as
xtim's erasure text gives them (offset and generators) and xtim's text at the cutoffs 0, 1, 2, inf
and in the erasure form. "circuits" holds circuits with Pauli and Clifford faults and xtim's text at
the cutoffs 2 and inf and in the erasure form, for a comparison from the circuit itself.
"""
import json
import math
import re
from pathlib import Path

import xtim

SYNTHETIC = {
    "usage_example": """R 0
X_ERROR(0.02) 0
RX 1 2
T 1 2
CX 0 1
CX 0 2
T_DAG 1 2
MX 1 2
DETECTOR rec[-2]
DETECTOR rec[-1]
M 0
DETECTOR rec[-1]
""",
    "fanout_three": """R 0
X_ERROR(0.02) 0
RX 1 2 3
T 1 2 3
CX 0 1
CX 0 2
CX 0 3
T_DAG 1 2 3
MX 1 2 3
DETECTOR rec[-3]
DETECTOR rec[-2]
DETECTOR rec[-1]
""",
    "fanout_observable": """R 0
X_ERROR(0.01) 0
RX 1 2 3 4
T 1 2 3 4
CX 0 1
CX 0 2
CX 0 3
CX 0 4
T_DAG 1 2 3 4
MX 1 2 3 4
DETECTOR rec[-4]
DETECTOR rec[-3]
DETECTOR rec[-2]
OBSERVABLE_INCLUDE(0) rec[-1]
M 0
DETECTOR rec[-1]
""",
    "two_faults": """R 0 5
X_ERROR(0.03) 0
X_ERROR(0.004) 5
RX 1 2 3
T 1 2 3
CX 0 1
CX 0 2
CX 5 2
CX 5 3
T_DAG 1 2 3
MX 1 2 3
DETECTOR rec[-3]
DETECTOR rec[-2]
DETECTOR rec[-1]
M 0 5
DETECTOR rec[-2]
DETECTOR rec[-1]
""",
}

CIRCUITS = {
    "depolarize_between_t": """RX 0 1
T 0
DEPOLARIZE1(0.03) 0
T_DAG 0
CX 0 1
MX 0 1
DETECTOR rec[-2]
DETECTOR rec[-1]
""",
    "depolarize2_between_t": """RX 0 1
T 0
DEPOLARIZE2(0.03) 0 1
T_DAG 0
CX 0 1
DEPOLARIZE1(0.01) 1
MX 0 1
DETECTOR rec[-2]
DETECTOR rec[-1]
""",
}

ERASURE = re.compile(r"^erasure\[clifford:f(\d+)\]\((\S+)\) (.*)$")
HEADER = re.compile(r"^# clifford f(\d+): .* loc=(\S+) alt=(\S+) ")


def targets(part, n_det):
    out = []
    for tok in part.split():
        out.append(int(tok[1:]) if tok[0] == "D" else n_det + int(tok[1:]))
    return out


def main():
    out = {"xtim": xtim.__version__, "synthetic": [], "circuits": []}
    for name, text in SYNTHETIC.items():
        c = xtim.Circuit(text)
        n_det, n_obs = c.num_detectors, c.num_observables
        er = c.detector_error_model_text(erasure=True)
        records, locs = [], {}
        for line in er.splitlines():
            h = HEADER.match(line)
            if h:
                locs[int(h.group(1))] = (h.group(2), h.group(3))
            m = ERASURE.match(line)
            if m:
                parts = m.group(3).split("|")
                fid = int(m.group(1))
                records.append({"p": float(m.group(2)), "offset": targets(parts[0], n_det),
                                "gens": [targets(g, n_det) for g in parts[1:]],
                                "loc": locs[fid][0], "alt": locs[fid][1]})
        texts = {"erasure": er}
        for cut in (0, 1, 2, math.inf):
            texts["inf" if cut == math.inf else str(cut)] = c.detector_error_model_text(clifford_cutoff=cut)
        out["synthetic"].append({"name": name, "circuit": text, "detectors": n_det, "observables": n_obs,
                                 "records": records, "texts": texts})
    for name, text in CIRCUITS.items():
        c = xtim.Circuit(text)
        texts = {"2": c.detector_error_model_text(), "inf": c.detector_error_model_text(clifford_cutoff=math.inf),
                 "erasure": c.detector_error_model_text(erasure=True)}
        out["circuits"].append({"name": name, "circuit": text, "texts": texts})
    path = Path(__file__).with_name("dem_lines.json")
    path.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
