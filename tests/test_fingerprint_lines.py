"""benchmarks/fingerprints.py hashes a large line model a batch at a time."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
if not (BENCHMARKS / "fingerprints.py").is_file():
    pytest.skip("benchmarks are not part of this install", allow_module_level=True)
sys.path.append(str(BENCHMARKS))

import fingerprints  # noqa: E402
from circuits import Spec, build  # noqa: E402
from sdim_adapter import to_sdim  # noqa: E402

from sdim import dem as sdim_dem  # noqa: E402
from sdim.dem import DetectorErrorModel  # noqa: E402


@pytest.mark.parametrize("q", [2, 5, 7])
def test_batches_hash_as_the_whole_line_model(q, monkeypatch):
    dem = DetectorErrorModel.from_circuit(to_sdim(build(Spec("surface", 3, d=q, p=0.01))))
    whole = fingerprints.line_model(dem.to_lines(approximate=True))
    # Small batches, so that the model is taken in many pieces.
    monkeypatch.setattr(sdim_dem, "_LINE_BATCH", 7)
    built = []
    unpack = sdim_dem._unpack_line_batches
    monkeypatch.setattr(sdim_dem, "_unpack_line_batches",
                        lambda batches, *rest: built.append(len(batches)) or unpack(batches, *rest))
    parts = fingerprints.to_lines_model(dem)
    assert len(built) > 10 and set(built) == {1}
    assert fingerprints.digest(parts) == fingerprints.digest(whole)
    assert "".join(parts[1].chunks()) == "".join(whole[1].chunks())
