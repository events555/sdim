"""
Pickles of shepherd decoders made by earlier versions load and work (WP7 audit, finding B2-1).

`OLD_MATCHING_DECODER` is `pickle.dumps(MatchingDecoder(), protocol=2)` made by origin/test
daa2041, before MatchingDecoder had its `fast` setting (9746d8e).
"""

from __future__ import annotations

import base64
import pickle

import numpy as np
import pytest

pytest.importorskip("pymatching")

from sdim.dem import DetectorErrorModel

from shepherd.decoders.pymatching_binarized_qudit_syndromes import MatchingDecoder

from test_collect import repetition_circuit

OLD_MATCHING_DECODER = base64.b64decode(
    "gAJjc2hlcGhlcmQuZGVjb2RlcnMucHltYXRjaGluZ19iaW5hcml6ZWRfcXVkaXRfc3luZHJvbWVzCk1hdGNoaW5nRGVj"
    "b2RlcgpxACmBcQF9cQIoWAYAAABwYXJhbXNxA31xBChYCgAAAGh5cGVyZWRnZXNxBVgJAAAAZGVjb21wb3NlcQZYDwAA"
    "AG1hdGNoaW5nX3Bhc3Nlc3EHSwRYBQAAAGVkZ2VzcQhYBAAAAGF1dG9xCXVoBWgGaAdLBGgIaAl1Yi4=")


@pytest.mark.parametrize("d", [2, 3])
def test_matching_decoder_pickled_before_fast_existed_still_decodes(d):
    old = pickle.loads(OLD_MATCHING_DECODER)
    assert "fast" not in vars(old)
    new = MatchingDecoder()
    dem = DetectorErrorModel.from_circuit(repetition_circuit(d, p=0.02))
    rng = np.random.default_rng(d)
    shape = (50, dem.num_detectors)
    detections = (rng.integers(0, d, size=shape) * (rng.random(shape) < 0.2)).astype(np.int64)

    assert not old.fast
    assert old.fingerprint() == new.fingerprint()
    assert old.resolved_params(dem) == new.resolved_params(dem)
    np.testing.assert_array_equal(old.compile_decoder_for_dem(dem).decode_shots(detections),
                                  new.compile_decoder_for_dem(dem).decode_shots(detections))
