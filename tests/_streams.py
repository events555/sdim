"""
Which random streams the samplers draw from in this run, and the marks of the tests that hold for one only.

SDIM_FRAME_CHAIN=1 and SDIM_DEM_CHAIN=1 turn on the chain streams of the frame samplers and of the
DEM sampler. A seed gives other rows on them, so a test of seeded rows, or of the steps that a
stream takes, runs on its own stream. `tests/test_chain_streams.py` runs the files with such tests
again with both switches on.
"""

import pytest

from sdim import dem

DEM_CHAIN = dem._CHAIN_STREAM

dem_default_only = pytest.mark.skipif(DEM_CHAIN, reason="a test of the DEM sampler's default stream")
dem_chain_only = pytest.mark.skipif(not DEM_CHAIN, reason="a test of the chain stream, SDIM_DEM_CHAIN=1")
