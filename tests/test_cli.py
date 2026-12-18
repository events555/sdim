"""
Tests of the command line, python -m sdim.

The bit formats at q = 2 are compared byte for byte with Stim's writer on the same shots, and the DEM text
with sdim's own text. Exit codes follow xtim's: 2 parse, 3 a refused circuit, 4 no DEM, 1 the rest.
"""
import subprocess
import sys

import numpy as np
import pytest

from sdim.__main__ import main
from sdim.dem import DetectorErrorModel
from sdim.stim_io import from_stim

stim = pytest.importorskip("stim")

_CIRCUIT = """
R 0 1 2 3
X_ERROR(0.2) 0 1 2
CX 0 3 1 3
M 3
DETECTOR rec[-1]
R 3
CX 1 3 2 3
M 3
DETECTOR rec[-1]
M 0 1 2
OBSERVABLE_INCLUDE(0) rec[-1]
OBSERVABLE_INCLUDE(1) rec[-2]
"""


@pytest.fixture
def circuit_file(tmp_path):
    path = tmp_path / "c.stim"
    path.write_text(_CIRCUIT)
    return path


def _bits_01(path, n):
    rows = [line.strip() for line in path.read_text().splitlines()]
    return np.array([[c == "1" for c in row] for row in rows], dtype=bool).reshape(-1, n)


@pytest.mark.parametrize("fmt", ["b8", "dets", "r8"])
def test_bit_formats_match_stims_writer(circuit_file, tmp_path, fmt):
    shots = 300
    ref_det, ref_obs = tmp_path / "d01", tmp_path / "o01"
    assert main(["detect", "--in", str(circuit_file), "--shots", str(shots), "--seed", "4",
                 "--out", str(ref_det), "--obs_out", str(ref_obs), "--out_format", "01"]) == 0
    det, obs = _bits_01(ref_det, 2), _bits_01(ref_obs, 2)
    ours_det, ours_obs = tmp_path / f"d.{fmt}", tmp_path / f"o.{fmt}"
    assert main(["detect", "--in", str(circuit_file), "--shots", str(shots), "--seed", "4",
                 "--out", str(ours_det), "--obs_out", str(ours_obs), "--out_format", fmt]) == 0
    stim_det, stim_obs = tmp_path / f"sd.{fmt}", tmp_path / f"so.{fmt}"
    stim.write_shot_data_file(data=det, path=str(stim_det), format=fmt, num_detectors=2)
    stim.write_shot_data_file(data=obs, path=str(stim_obs), format=fmt, num_observables=2)
    assert ours_det.read_bytes() == stim_det.read_bytes()
    assert ours_obs.read_bytes() == stim_obs.read_bytes()


def test_detect_rows_are_the_samplers_rows(circuit_file, tmp_path):
    out = tmp_path / "d01"
    assert main(["detect", "--in", str(circuit_file), "--shots", "500", "--seed", "9", "--out", str(out)]) == 0
    det, _ = DetectorErrorModel.from_circuit(from_stim(_CIRCUIT)).compile_sampler(seed=9, dtype="auto").sample(500)
    assert np.array_equal(_bits_01(out, 2), det.astype(bool))


def test_odd_dimension_text_and_dets(tmp_path):
    path = tmp_path / "c.stim"
    path.write_text("R 0 1\nX_ERROR(0.3) 0\nCX 0 1\nM 1\nDETECTOR rec[-1]\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n")
    txt, dets = tmp_path / "t", tmp_path / "s"
    assert main(["detect", "--in", str(path), "--dimension", "5", "--shots", "200", "--seed", "1",
                 "--out", str(txt)]) == 0
    assert main(["detect", "--in", str(path), "--dimension", "5", "--shots", "200", "--seed", "1",
                 "--out", str(dets), "--out_format", "dets"]) == 0
    values = [int(line) for line in txt.read_text().split("\n") if line]
    assert set(values) <= set(range(5)) and any(values)
    lines = dets.read_text().splitlines()
    assert all((v == 0) == (line == "shot") for v, line in zip(values, lines))
    assert all(line == "shot" or line == f"shot D0={v}" for v, line in zip(values, lines))
    assert main(["detect", "--in", str(path), "--dimension", "5", "--shots", "1", "--out_format", "b8"]) == 1


_T_CIRCUIT = """
RX 0
R 1
T 0
DEPOLARIZE1(0.01) 0
CX 0 1
DEPOLARIZE2(0.02) 0 1
CX 0 1
T_DAG 0
MX 0
M 1
DETECTOR(3, 4) rec[-2]
DETECTOR(5, 6) rec[-1]
"""


def test_analyze_errors_writes_xtims_dem_text(circuit_file, tmp_path):
    from sdim.magic import detector_error_model_text

    out = tmp_path / "dem.txt"
    assert main(["analyze_errors", "--in", str(circuit_file), "--out", str(out)]) == 0
    text = out.read_text()
    assert text.rstrip("\n") == detector_error_model_text(_CIRCUIT).rstrip("\n")
    # Stim reads it, and it is the DEM that Stim makes of the circuit.
    assert stim.DetectorErrorModel(text).approx_equals(stim.Circuit(_CIRCUIT).detector_error_model(), atol=1e-12)


def test_analyze_errors_options(tmp_path):
    from sdim.magic import detector_error_model_text, to_dem

    path = tmp_path / "t.stim"
    path.write_text(_T_CIRCUIT)
    circuit, info = from_stim(_T_CIRCUIT, return_info=True)
    out = tmp_path / "out.txt"
    for flags, options in [([], {}), (["--clifford-cutoff", "inf"], {"clifford_cutoff": None}),
                           (["--clifford-cutoff", "1"], {"clifford_cutoff": 1}), (["--erasure"], {"erasure": True})]:
        assert main(["analyze_errors", "--in", str(path), "--out", str(out)] + flags) == 0
        expected = detector_error_model_text(circuit, detector_coordinates=info.detector_coords, **options)
        assert out.read_text().rstrip("\n") == expected.rstrip("\n")
    assert "detector(3, 4) D0" in out.read_text()
    assert main(["analyze_errors", "--in", str(path), "--out", str(out), "--format", "qxdem"]) == 0
    assert out.read_text().rstrip("\n") == str(to_dem(circuit)).rstrip("\n")
    assert main(["analyze_errors", "--in", str(path), "--out", str(out), "--format", "xdem"]) == 0
    assert out.read_text().startswith("xdem 1")
    assert main(["analyze_errors", "--in", str(path), "--format", "qxdem", "--erasure"]) == 1
    with pytest.raises(SystemExit) as usage:
        main(["analyze_errors", "--in", str(path), "--clifford-cutoff", "x"])
    assert usage.value.code == 1
    # At q > 2 the text is sdim's DEM syntax, which DetectorErrorModel.read_from_file reads.
    q3 = tmp_path / "q3.stim"
    q3.write_text("R 0 1\nH 0\nT 0\nDEPOLARIZE1(0.01) 0\nT_DAG 0\nH 0\nCX 0 1\nM 0 1\n"
                  "DETECTOR rec[-2]\nDETECTOR rec[-1]\n")
    assert main(["analyze_errors", "--in", str(q3), "--dimension", "3", "--out", str(out)]) == 0
    assert DetectorErrorModel.read_from_file(str(out)).num_detectors == 2


def test_analyze_errors_matches_xtims_command_line(circuit_file, tmp_path):
    from ._xtim import require_xtim
    import os

    python = require_xtim()
    path = tmp_path / "t.stim"
    path.write_text(_T_CIRCUIT)
    for source in (circuit_file, path):
        for flags in ([], ["--clifford-cutoff", "inf"]):
            out = tmp_path / "ours.txt"
            assert main(["analyze_errors", "--in", str(source), "--out", str(out)] + flags) == 0
            env = dict(os.environ)
            extra = os.environ.get("SDIM_XTIM_PATH")
            if extra:
                env["PYTHONPATH"] = extra
            theirs = subprocess.run([python, "-m", "xtim", "analyze_errors", "--in", str(source)] + flags,
                                    capture_output=True, text=True, env=env, check=True).stdout
            assert stim.DetectorErrorModel(out.read_text()).approx_equals(stim.DetectorErrorModel(theirs), atol=1e-12)


def test_exit_codes(tmp_path, capsys):
    bad = tmp_path / "bad.stim"
    bad.write_text("H 0\nFOO 1\n")
    assert main(["detect", "--in", str(bad), "--shots", "1"]) == 2
    assert "line 2" in capsys.readouterr().err
    refused = tmp_path / "refused.stim"
    refused.write_text("H 0\nT 0\nH 0\nT 0\nM 0\nDETECTOR rec[-1]\n")
    assert main(["analyze_errors", "--in", str(refused), "--dimension", "3"]) == 3
    random_det = tmp_path / "random.stim"
    random_det.write_text("H 0\nM 0\nDETECTOR rec[-1]\n")
    assert main(["analyze_errors", "--in", str(random_det)]) == 4
    assert main(["detect", "--in", str(tmp_path / "missing.stim"), "--shots", "1"]) == 1


def test_runs_as_a_module(circuit_file):
    result = subprocess.run([sys.executable, "-m", "sdim", "detect", "--in", str(circuit_file), "--shots", "3",
                             "--seed", "1"], capture_output=True, check=True)
    assert len(result.stdout.splitlines()) == 3


def test_spp_circuits_go_to_sdim_magic(tmp_path):
    path = tmp_path / "spp.stim"
    path.write_text("SPP Z0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n")
    assert main(["detect", "--in", str(path), "--shots", "5", "--seed", "1", "--out", str(tmp_path / "o")]) == 0
    assert main(["analyze_errors", "--in", str(path), "--out", str(tmp_path / "a")]) == 0



def test_dimension_of_a_chp_file_must_match_its_own(tmp_path, capsys):
    from sdim.__main__ import main

    path = tmp_path / "c.chp"
    path.write_text("#\nd 3\nM 0\nDETECTOR expr=\"rec[-1]\"\n")
    assert main(["detect", "--in", str(path), "--shots", "2", "--dimension", "5"]) == 1
    assert "differs from the dimension 3" in capsys.readouterr().err
    assert main(["detect", "--in", str(path), "--shots", "2", "--dimension", "3"]) == 0
    assert main(["detect", "--in", str(path), "--shots", "2"]) == 0


def test_feedback_on_an_earlier_record_of_a_chp_file_is_read(tmp_path):
    from sdim.circuit_io import read_circuit

    path = tmp_path / "c.chp"
    path.write_text("#\nd 3\nM 0\nM_X 1\nCNOT rec[-2] 2\nCZ rec[1] 2\nM 2\n")
    circuit = read_circuit(str(path))
    assert [op.name for op in circuit.operations].count("FEEDBACK") == 2
    path.write_text("#\nd 3\nM 0\nCNOT rec[1] 2\n")
    with pytest.raises(ValueError, match="rec\\[1\\] refers to a record that does not exist: 1 measurement"):
        read_circuit(str(path))
