"""
The tests of the chain streams in the default suite: the files whose tests depend on the stream of
the DEM sampler (`tests/_streams.py`), run again in new processes with SDIM_FRAME_CHAIN=1 and
SDIM_DEM_CHAIN=1. The switches are read when sdim loads, so they need a process of their own.
"""

import glob
import os
import subprocess
import sys

import pytest

import sdim
from sdim import _backend
from tests._streams import DEM_CHAIN

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_TESTS_DIR)
_MARK = ("from tests._streams import", "from ._streams import")


def _files():
    names = []
    for path in sorted(glob.glob(os.path.join(_TESTS_DIR, "test_*.py"))):
        with open(path, encoding="utf-8") as f:
            if any(line.startswith(_MARK) for line in f) and path != os.path.abspath(__file__):
                names.append(os.path.basename(path))
    return names


def _environment(frame: str, dem: str) -> dict:
    """The environment of a process with the two switches, which imports the sdim that this one does."""
    env = dict(os.environ, SDIM_FRAME_CHAIN=frame, SDIM_DEM_CHAIN=dem)
    source = os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))
    env["PYTHONPATH"] = os.pathsep.join([source] + [p for p in [env.get("PYTHONPATH")] if p])
    for name in ("PYTEST_ADDOPTS", "PYTEST_XDIST_WORKER", "PYTEST_XDIST_WORKER_COUNT"):
        env.pop(name, None)
    return env


@pytest.mark.skipif(DEM_CHAIN, reason="this run has the chain stream on")
@pytest.mark.parametrize("name", _files())
def test_file_passes_on_the_chain_streams(name):
    result = subprocess.run([sys.executable, "-P", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                             "--import-mode=append", os.path.join(_TESTS_DIR, name)],
                            env=_environment("1", "1"), cwd=_ROOT, capture_output=True, text=True, timeout=1800)
    assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-2000:]
    if _backend._native() is not None:     # without the extension a whole file may be skipped
        assert " passed" in result.stdout


_SEEDED = """
import sys, numpy as np
from sdim import dem, program
from sdim.circuit import Circuit
c = Circuit(2, 3)
c.add_gate("N1", [0, 1], noise_channel="d", prob=0.3)
c.add_gate("M", [0, 1])
c.add_gate("DETECTOR", expr="rec[-1]")
c.add_gate("DETECTOR", expr="rec[-2]")
m = dem.DetectorErrorModel.from_circuit(c)
np.random.seed(5)
frame = program.Program(c).sample_detectors(300)[0].tobytes().hex()
np.random.seed(5)
by_dem = program.Program(c).sample_detectors(300, method="dem")[0].tobytes().hex()
print(frame, m.sample(300, seed=5)[0].tobytes().hex(), m.compile_sampler(5).sample(300)[0].tobytes().hex(), by_dem,
      m.sample(300, seed=5, fast=True)[0].tobytes().hex(), type(m.compile_sampler(5)).__name__,
      "sdim.dem_chain" in sys.modules, "sdim.frame_chain" in sys.modules)
"""


def test_each_switch_changes_its_own_stream_only():
    out = {}
    for frame in ("0", "1"):
        for dem in ("0", "1"):
            result = subprocess.run([sys.executable, "-P", "-c", _SEEDED], env=_environment(frame, dem), cwd=_ROOT,
                                    capture_output=True, text=True, timeout=600)
            assert result.returncode == 0, result.stderr
            out[frame + dem] = result.stdout.split()
    off, frame, dem, both = out["00"], out["10"], out["01"], out["11"]
    assert off[5:] == ["CompiledDemSampler", "False", "False"]
    assert dem[5:] == ["ChainDemSampler", "True", "False"]
    assert frame[0] != off[0] and frame[1:5] == off[1:5]
    assert dem[0] == off[0] and all(a != b for a, b in zip(dem[1:5], off[1:5]))
    assert both[0] == frame[0] and both[1:5] == dem[1:5]
    # One stream for every way to draw a model on the chain.
    assert dem[1] == dem[2] == dem[4]
