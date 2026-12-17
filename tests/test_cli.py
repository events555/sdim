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


def test_analyze_errors_writes_the_dem_text(circuit_file, tmp_path):
    out = tmp_path / "dem.qdem"
    assert main(["analyze_errors", "--in", str(circuit_file), "--out", str(out)]) == 0
    assert out.read_text().rstrip("\n") == str(DetectorErrorModel.from_circuit(from_stim(_CIRCUIT))).rstrip("\n")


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

