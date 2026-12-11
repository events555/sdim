"""
The decoders read the first-order decoder model of a noisy Clifford+T circuit.

`sdim.magic`'s `to_generator_lines` returns the `GeneratorLineModel` of `sdim.dem`, so "union_find"
and "pymatching" compile from it as from any detector error model. The checks:
  * both decoders compile from it at small and at large q and decode exact samples of the circuit
    (`sdim.magic.compile_sampler`), with fewer logical errors than no decoding,
  * on the circuit without T gates the decoder model gives the decoder of the detector error model,
    prediction for prediction.
"""

from __future__ import annotations

import numpy as np
import pytest

magic = pytest.importorskip("sdim.magic")
pytest.importorskip("pymatching")
from sdim import Circuit  # noqa: E402
from sdim.dem import DetectorErrorModel  # noqa: E402

from shepherd.decoders.pymatching_binarized_qudit_syndromes import MatchingDecoder  # noqa: E402
from shepherd.decoders.union_find import QuditUnionFindDecoder  # noqa: E402


def memory(q, length=5, rounds=4, p=0.01, magic_layer=True):
    """
    An X-basis repetition memory with round-difference detectors, an observable, and a layer of T
    gadgets (T, X, T_INV, X_INV and the diagonal Clifford that makes them the identity) on the data
    after the middle round, under depolarizing noise after every gate.
    """
    lam = 2 if q == 3 else 1
    data, anc = list(range(length)), list(range(length, 2 * length - 1))
    c = Circuit(2 * length - 1, q)
    c.add_gate("H", data)
    c.add_gate("N1", data, prob=p)
    for r in range(rounds):
        c.add_gate("H", anc)
        for i, a in enumerate(anc):
            c.add_gate("CNOT", a, i)
            c.add_gate("N2", a, i, prob=p)
            c.add_gate("CNOT_INV", a, i + 1)
            c.add_gate("N2", a, i + 1, prob=p)
        c.add_gate("N1", anc, prob=p, noise_channel="p")
        c.add_gate("M_X", anc)
        c.add_gate("RESET", anc)
        m = len(anc)
        for i in range(m):
            c.add_gate("DETECTOR", expr=f"rec[{i - m}]" if r == 0 else f"rec[{i - m}] - rec[{i - 2 * m}]")
        if magic_layer and r == rounds // 2 - 1:
            for g in data:
                for name in ["T", "X", "T_INV", "X_INV"] + ["P"] * lam + ["Z"] * lam:
                    c.add_gate(name, g)
                c.add_gate("N1", g, prob=p)
    c.add_gate("N1", data, prob=p, noise_channel="p")
    c.add_gate("M_X", data)
    m = len(anc)
    for i in range(m):
        c.add_gate("DETECTOR", expr=f"rec[{i - length}] - rec[{i + 1 - length}] - rec[{i - length - m}]")
    c.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[{-length}]")
    return c


@pytest.mark.parametrize("q", [3, 5, 65537])
@pytest.mark.parametrize("decoder", [QuditUnionFindDecoder(), MatchingDecoder(edges="generators")])
def test_decoders_compile_from_the_decoder_model(q, decoder):
    circuit = memory(q)
    model = magic.model(circuit)
    lines = model.to_generator_lines(approximate=True)
    assert lines.approximate
    compiled = decoder.compile_decoder_for_dem(lines)
    det, obs = model.sample(4000, seed=3)
    predictions = compiled.decode_shots(det)
    assert predictions.shape == obs.shape
    raw = np.any(obs % q != 0, axis=1).mean()
    failures = np.any(predictions % q != obs % q, axis=1).mean()
    # Matching on binarized syndromes is the weaker decoder on this circuit, by a wide margin at
    # large q. Union-find removes most errors.
    assert raw > 0.02 and failures < (raw / 4 if isinstance(decoder, QuditUnionFindDecoder) else raw)


@pytest.mark.parametrize("q", [3, 65537])
def test_decoder_model_of_a_t_free_circuit_decodes_as_the_detector_error_model(q):
    circuit = memory(q, magic_layer=False)
    dem = DetectorErrorModel.from_circuit(circuit)
    det, obs = dem.sample(2000, seed=5)
    for decoder in (QuditUnionFindDecoder(), MatchingDecoder(edges="generators")):
        expect = decoder.compile_decoder_for_dem(dem).decode_shots(det)
        got = decoder.compile_decoder_for_dem(magic.model(circuit).to_generator_lines()).decode_shots(det)
        assert np.array_equal(got, expect)


def surface_memory(q, length=3, p=0.003):
    """
    (circuit with T gadgets, circuit without them) of the Z-basis surface code memory with
    circuit-level noise. After the first round every data qudit gets the X-axis T gadget H, T, X,
    T_INV, X_INV, P^lam, Z^lam, X, X_INV, H_INV, which acts as the identity, so the circuit is
    logically Clifford.
    """
    from shepherd.benchmarking.ler import LogicalErrorRate
    from shepherd.codes.css import surface_code
    from shepherd.noise_model import NoiseModel

    lam = 2 if q == 3 else 1
    code = surface_code(length, q)
    clean = LogicalErrorRate(q, rounds="d").build(code)
    ticks = [i for i, instr in enumerate(clean.operations) if instr.name == "TICK"]
    cut = ticks[2] + 1
    gadget = ["H", "T", "X", "T_INV", "X_INV"] + ["P"] * lam + ["Z"] * lam + ["X", "X_INV", "H_INV"]
    with_t = Circuit(clean.num_qudits, q)
    with_t.operations.extend(clean.operations[:cut])
    for name in gadget:
        with_t.add_gates(name, list(range(code.n)))
    with_t.add_gate("TICK")
    with_t.operations.extend(clean.operations[cut:])
    noise = NoiseModel.circuit_level(q, p)
    return noise.apply(with_t), noise.apply(clean)


@pytest.mark.parametrize("q", [3, 5])
def test_decoder_model_of_a_logically_clifford_circuit_decodes_as_the_clifford_model(q):
    """
    The T gadgets act as the identity, and the faults that rotate their axes have outcomes that
    the circuit without them has as well. The lines of the decoder model hold only those
    outcomes, so both decoders predict, shot for shot, what they predict from the detector error
    model of the circuit without the gadgets.
    """
    circuit, free = surface_memory(q)
    model = magic.model(circuit)
    assert any(model.tau(r) for r in range(model.num_rows))
    det, obs = model.sample(3000, seed=8)
    free_dem = DetectorErrorModel.from_circuit(free)
    for decoder in (QuditUnionFindDecoder(), MatchingDecoder(edges="generators")):
        expect = decoder.compile_decoder_for_dem(free_dem).decode_shots(det)
        got = decoder.compile_decoder_for_dem(model.to_generator_lines(approximate=True)).decode_shots(det)
        assert np.array_equal(got, expect), type(decoder).__name__
