"""
A line whose target is past the last observable, in the matching edges built from arrays.

The Python walk of `MatchingDecoder._edges_from_lines` raises IndexError when it writes the
observable of such a line. The arrays path must not accept the model, and must give the same
error, whatever the `edges` and `hyperedges` settings are.
"""

import pytest

pytest.importorskip("pymatching")
from sdim.dem import DetectorErrorModel, ErrorMechanism  # noqa: E402
from shepherd.decoders.pymatching_binarized_qudit_syndromes import MatchingDecoder  # noqa: E402


def _model():
    """Three detectors and one observable. The last line names target 5, observable 2, which does not exist."""
    dem = DetectorErrorModel(5, 3, 1, [ErrorMechanism(0.01, [{0: 1, 1: 1}], "a"),
                                       ErrorMechanism(0.02, [{1: 1, 2: 1}], "b")])
    dem.mechanisms.append(ErrorMechanism(0.03, [{0: 1, 5: 1}], "out of range"))
    return dem


@pytest.mark.parametrize("edges", ["lines", "generators"])
@pytest.mark.parametrize("hyperedges", ["decompose", "drop", "raise"])
def test_target_past_the_observables_raises(edges, hyperedges):
    with pytest.raises(IndexError):
        MatchingDecoder(hyperedges=hyperedges, edges=edges).compile_decoder_for_dem(_model())
