"""
The decoders name the lines behind their correction, and `sdim.magic.ExactCorrector` reads them.

`decode_shots_with_lines` of "union_find" and "pymatching" returns the predictions of
`decode_shots` with, per shot, the lines of the compiled model and their powers. The checks:
  * the predictions are those of `decode_shots`, every edge has a source line, and the lines with
    their powers add up to the correction: its observable part is the prediction and its detector
    part the syndrome,
  * on a circuit without T gates, the exact correction of the lines read as a hypothesis is the
    decoder's prediction, shot for shot,
  * a decoder that was not compiled from a model refuses.
"""

from __future__ import annotations

import numpy as np
import pytest

magic = pytest.importorskip("sdim.magic")
from test_magic_decoder_model import memory  # noqa: E402

from shepherd.decoders.pymatching_binarized_qudit_syndromes import (  # noqa: E402
    CompiledMatchingDecoder,
    MatchingDecoder,
)
from shepherd.decoders.union_find import CompiledUnionFind, QuditUnionFindDecoder  # noqa: E402

DECODERS = [QuditUnionFindDecoder(), QuditUnionFindDecoder(edges="lines"), MatchingDecoder(edges="generators"),
            MatchingDecoder()]


def correction(lines, shots, ptr, line, power, q):
    """The sum over each shot's entries of power * the line's generator, as a dense array of targets."""
    nt = lines.num_detectors + lines.num_observables
    out = np.zeros((shots, nt), dtype=np.int64)
    for r in range(shots):
        for k in range(ptr[r], ptr[r + 1]):
            for t, v in lines.mechanisms[line[k]].generators[0].items():
                out[r, t] = (out[r, t] + int(power[k]) * v) % q
    return out


@pytest.mark.parametrize("q", [3, 5, 65537])
@pytest.mark.parametrize("decoder", DECODERS, ids=lambda d: f"{type(d).__name__}-{d.edges}")
def test_lines_add_up_to_the_correction(q, decoder):
    dem = magic.to_dem(memory(q))
    lines = magic.compile_corrector(dem).lines
    compiled = decoder.compile_decoder_for_dem(lines)
    det, _ = dem.sample(1500, seed=3)
    predictions, ptr, line, power = compiled.decode_shots_with_lines(det)
    assert np.array_equal(predictions, compiled.decode_shots(det))
    assert ptr.shape == (len(det) + 1,) and ptr[-1] == len(line) == len(power)
    assert (line >= 0).all() and ((power >= 1) & (power < q)).all()
    assert ptr[-1] > len(det) // 10
    shift = correction(lines, len(det), ptr, line, power, q)
    nd = lines.num_detectors
    assert np.array_equal(shift[:, nd:], predictions)
    assert np.array_equal(shift[:, :nd], det % q)


@pytest.mark.parametrize("q", [3, 5, 65537])
@pytest.mark.parametrize("decoder", [QuditUnionFindDecoder(), MatchingDecoder(edges="generators")],
                         ids=lambda d: type(d).__name__)
def test_exact_correction_of_a_t_free_circuit_is_the_decoder_prediction(q, decoder):
    dem = magic.to_dem(memory(q, magic_layer=False))
    corrector = magic.compile_corrector(dem)
    compiled = decoder.compile_decoder_for_dem(corrector.lines)
    det, obs = dem.sample(1500, seed=4)
    predictions, ptr, line, power = compiled.decode_shots_with_lines(det)
    hypothesis = corrector.read_lines(ptr, line, power)
    for first_order in (predictions, None):
        result = corrector.correct(det, hypothesis, first_order=first_order)
        assert np.array_equal(result.predictions, predictions)
        assert not result.lossy.any() and not result.outside.any()
    assert np.any(predictions != 0) and np.any(obs % q != 0)


def test_decoders_without_a_model_refuse():
    det = np.zeros((1, 1), dtype=np.int64)
    union_find = CompiledUnionFind(dimension=3, num_detectors=1, num_observables=1, edge_dets=[(0,)],
                                   edge_coefs=[(1,)], edge_obs=np.ones((1, 1), dtype=np.int64),
                                   edge_prob=np.array([0.1]))
    matching = CompiledMatchingDecoder(
        dimension=3, num_detectors=1, num_observables=1, edge_u=np.array([0]), edge_cu=np.array([1]),
        edge_v=np.array([-1]), edge_cv=np.array([0]), edge_obs=np.ones((1, 1), dtype=np.int64),
        edge_weight=np.array([1.0]))
    for compiled in (union_find, matching):
        with pytest.raises(ValueError, match="compile_decoder_for_dem"):
            compiled.decode_shots_with_lines(det)
