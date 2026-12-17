"""
Writes canonical.json: xtim's canonical_report on small circuits, for tests/test_magic_dem_lines.py.

Run it with xtim's python (xtim 4.4.0, commit 112136dcacde6f0d49e66dfce5e0a5c27a25f0f0):

    PYTHONPATH=/root/xtim-extra /root/venv-xtim/bin/python tests/testdata/xtim/make_canonical.py
"""
import json
from pathlib import Path

import xtim
import xtim.xdem

CIRCUITS = {
    "readout_after_detectors": "RX 0 1\nZ_ERROR(0.01) 0\nMX 0\nDETECTOR rec[-1]\nT 1\nT_DAG 1\nMX 1\nOBSERVABLE_INCLUDE(0) rec[-1]\n",
    "same_instruction": "R 0 1 2\nX_ERROR(0.1) 0\nM 0 1 2\nDETECTOR rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-1]\n",
    "separate_instructions": "R 0 1 2\nX_ERROR(0.1) 0\nM 0 1\nM 2\nDETECTOR rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-1]\n",
    "noise_before_last_t": "RX 0 1\nMX 0\nDETECTOR rec[-1]\nX_ERROR(0.1) 1\nT 1\nT_DAG 1\nMX 1\nOBSERVABLE_INCLUDE(0) rec[-1]\n",
    "noise_after_last_t": "RX 0 1\nMX 0\nDETECTOR rec[-1]\nT 1\nT_DAG 1\nZ_ERROR(0.1) 1\nMX 1\nOBSERVABLE_INCLUDE(0) rec[-1]\n",
    "zero_noise_before_t": "RX 0 1\nMX 0\nDETECTOR rec[-1]\nX_ERROR(0) 1\nT 1\nT_DAG 1\nMX 1\nOBSERVABLE_INCLUDE(0) rec[-1]\n",
    "noisy_measurement_before_t": "RX 0 1 2\nMX 0\nDETECTOR rec[-1]\nMX(0.01) 2\nT 1\nT_DAG 1\nMX 1\nOBSERVABLE_INCLUDE(0) rec[-1]\n",
    "observable_before_tc": "RX 0 1\nMX 1\nMX 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]\n",
    "observable_frame_and_readout": "RX 0 1 2\nMX 2\nMX 0\nDETECTOR rec[-1]\nMX 1\nOBSERVABLE_INCLUDE(0) rec[-1] rec[-3]\n",
    "no_detector": "RX 0\nX_ERROR(0.1) 0\nT 0\nT_DAG 0\nMX 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n",
    "repeat_block": "RX 0 1\nREPEAT 3 {\n  Z_ERROR(0.01) 0\n  MX 0\n  DETECTOR rec[-1]\n}\nT 1\nT_DAG 1\nMX 1\nOBSERVABLE_INCLUDE(0) rec[-1]\n",
    "observable_and_noise": "RX 0 1 2\nMX 0 2\nDETECTOR rec[-2]\nX_ERROR(0.1) 1\nT 1\nT_DAG 1\nMX 1\nOBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-2]\n",
    "empty_observable": "RX 0 1\nMX 0\nDETECTOR rec[-1]\nMX 1\nOBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-1] rec[-1]\nOBSERVABLE_INCLUDE(1)\n",
    "two_violations": "RX 0 1 2\nMX 0\nDETECTOR rec[-1]\nX_ERROR(0.1) 1\nZ_ERROR(0.1) 2\nT 1 2\nT_DAG 1 2\nMX 1 2\nOBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-2]\n",
}


def main():
    out = {"xtim": xtim.__version__, "cases": []}
    for name, text in CIRCUITS.items():
        ok, reason = xtim.xdem.canonical_report(text)
        out["cases"].append({"name": name, "circuit": text, "canonical": bool(ok), "reason": reason})
    path = Path(__file__).with_name("canonical.json")
    path.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", path)
    for c in out["cases"]:
        print(c["name"], c["canonical"], c["reason"])


if __name__ == "__main__":
    main()
