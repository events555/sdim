"""
Tests for "pauli" channels in noise models and for NoiseModel.biased_circuit_level.

The checks:
  * a "pauli" channel, of Pauli keys or of class keys, survives JSON and the model's own
    serialisation exactly, writes its keys as sdim's circuit files write them, and reaches
    add_gate as one shared stored dict per distinct table,
  * malformed "pauli" channels are refused with NoiseModelError,
  * biased_circuit_level compiles to a DEM of exact subgroup mechanisms at q = 3, 5, 65537,
    1000003 and 2147483629; at bias 1 its DEM has the mechanisms and probabilities of
    circuit_level's; for bias > 1 the class weights give the Z-class share of the definition,
  * at q = 3 the frame simulator and the DEM sampler agree on the detectors of a biased circuit
    whose detectors see Z errors,
  * union_find compiles and decodes a biased surface code at q = 3 and 1000003 without
    approximate_tables,
  * the surface_biased study builds, building a biased circuit is near-linear in its size at
    q = 3 and q = 2147483629, and models without "pauli" channels build the circuits they built
    before, operation for operation.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import random
import re
import time
from fractions import Fraction

import numpy as np
import pytest

pytest.importorskip("sdim.dem")
from shepherd.codes.css import surface_code
from shepherd.decoders.union_find import QuditUnionFindDecoder
from shepherd.experiment import Experiment
from shepherd.noise_model import (
    Channel,
    GateNoise,
    IdleNoise,
    NoiseModel,
    NoiseModelError,
)
from shepherd.studies import STUDIES

from sdim import Circuit, Program
from sdim.circuit_io import read_circuit, write_circuit
from sdim.dem import DetectorErrorModel

LARGE_Q = [65537, 1000003, 2147483629]


def _pauli_model(q):
    return NoiseModel(q, gates={
        "H": GateNoise(Channel("pauli", pauli_probs={"X": 1e-3, "X2Z": 5e-4, "Z": 1e-2}), "after"),
        "M": GateNoise(Channel("pauli", pauli_probs={"X2Z": 5e-4, "Z": 1e-2, "X": 1e-3}), "before"),
        "CNOT": GateNoise(Channel("pauli", None, True, {"Z,Z": 2e-3, "X2Z,I": 1e-4, "I,Z3": 1e-4}),
                          "after"),
        "CNOT_INV": GateNoise(Channel("pauli", pauli_probs={"Z*": 3e-3, "X*Z*": 1e-4}), "after",
                              "both")},
        idle=IdleNoise({"default": Channel("pauli", pauli_probs={"Z*": 1e-3, "X*": 1e-5,
                                                                 "X*Z*": 1e-5})}))


# -- "pauli" channels --------------------------------------------------------------------------

@pytest.mark.parametrize("q", [5, 7])
def test_pauli_channels_round_trip_through_json_and_to_dict(q):
    model = _pauli_model(q)
    text = model.dumps()
    again = NoiseModel.loads(text)
    assert again == model
    assert again.dumps() == text
    assert NoiseModel.from_dict(model.to_dict()) == model
    assert again.fingerprint() == model.fingerprint()
    entry = model.to_dict()["gates"]["CNOT"]
    assert entry == {"channel": "pauli", "when": "after", "two_qudit_channel": True,
                     "pauli_probs": {"I,Z3": 1e-4, "Z,Z": 2e-3, "X2Z,I": 1e-4}}
    assert model.to_dict()["idle"]["default"] == {"channel": "pauli",
                                                  "pauli_probs": {"Z*": 1e-3, "X*": 1e-5, "X*Z*": 1e-5}}
    assert all("p" not in entry for entry in model.to_dict()["gates"].values())


def test_pauli_keys_are_spelled_as_circuit_files_spell_them(tmp_path):
    q = 5
    # Other spellings of the same tables: a caret, a tuple key, another order, a zero entry.
    model = NoiseModel(q, gates={
        "H": GateNoise(Channel("pauli", pauli_probs={"X^2Z": 5e-4, (1, 0): 1e-3, "Z": 1e-2, "XZ": 0.0}),
                       "after"),
        "CNOT": GateNoise(Channel("pauli", None, True, {"Z^*,Z^*": 2e-3, "I,Z*": 1e-4}), "after")})
    assert model.gates["H"].channel.pauli_probs == (("Z", 1e-2), ("X", 1e-3), ("X2Z", 5e-4))
    c = Circuit(2, q)
    c.add_gate("H", 0)
    c.add_gate("CNOT", 0, 1)
    noisy = model.apply(c)
    write_circuit(noisy, "noisy.chp", directory=str(tmp_path))
    text = (tmp_path / "noisy.chp").read_text()
    file_tables = [dict(entry.rsplit(":", 1) for entry in found.split())
                   for found in re.findall(r'pauli_probs="([^"]*)"', text)]
    json_tables = [model.to_dict()["gates"][g]["pauli_probs"] for g in ("H", "CNOT")]
    assert [list(t) for t in file_tables] == [list(t) for t in json_tables]
    assert [{k: float(v) for k, v in t.items()} for t in file_tables] == json_tables
    back = read_circuit(str(tmp_path / "noisy.chp"))
    assert [op.params for op in back.operations] == [op.params for op in noisy.operations]
    # The canonical spelling gives the same model and fingerprint as the other spellings.
    plain = NoiseModel(q, gates={
        "H": GateNoise(Channel("pauli", pauli_probs={"Z": 1e-2, "X": 1e-3, "X2Z": 5e-4}), "after"),
        "CNOT": GateNoise(Channel("pauli", None, True, {"I,Z*": 1e-4, "Z*,Z*": 2e-3}), "after")})
    assert plain == model and plain.fingerprint() == model.fingerprint()


def test_equal_tables_reach_add_gate_as_one_dict():
    q = 7
    model = _pauli_model(q)
    c = Circuit(4, q)
    for i in range(4):
        c.add_gate("H", i)
    c.add_gate("TICK")
    c.add_gate("CNOT", [0, 2], [1, 3])
    c.add_gate("CNOT_INV", 1, 2)
    c.add_gate("TICK")
    for i in range(4):
        c.add_gate("M", i)
    c.add_gate("TICK")
    noisy = model.apply(c)
    tables = {}
    for op in noisy.operations:
        if op.name in ("N1", "N2"):
            assert set(op.params) == {"pauli_probs"}
            table = op.params["pauli_probs"]
            tables.setdefault(tuple(table.items()), set()).add(id(table))
    # H and M spell one table two ways; CNOT_INV and the idle table differ; CNOT is an N2 table.
    assert len(tables) == 4
    assert all(len(ids) == 1 for ids in tables.values())
    n2 = [op for op in noisy.operations if op.name == "N2"]
    assert len(n2) == 2 and n2[0].params["pauli_probs"] == {(0, 0, 0, 3): 1e-4, (0, 1, 0, 1): 2e-3,
                                                            (2, 1, 0, 0): 1e-4}
    # A segment of many gates goes through add_gates: its noise gates share the dict too.
    wide = Circuit(40, q)
    wide.add_gate("H", list(range(40)))
    ids = {id(op.params["pauli_probs"]) for op in model.apply(wide).operations if op.name == "N1"}
    assert ids == tables[tuple(model._stored_table(model.gates["H"].channel, False).items())]


@pytest.mark.parametrize("entry, match", [
    ({"channel": "pauli", "p": 0.1, "pauli_probs": {"X": 0.1}}, "unknown key"),
    ({"channel": "pauli"}, "missing required"),
    ({"channel": "pauli", "pauli_probs": [["X", 0.1]]}, "must be an object"),
    ({"channel": "pauli", "pauli_probs": {"X": "0.1"}}, "must be a number"),
    ({"channel": "pauli", "pauli_probs": {"X": -0.1}}, "not negative"),
    ({"channel": "pauli", "pauli_probs": {"X": 10**400}}, "finite"),
    ({"channel": "pauli", "pauli_probs": {"X5": 0.1}}, "not in 1 to"),
    ({"channel": "pauli", "pauli_probs": {"X": 0.6, "Z": 0.6}}, "more than 1"),
    ({"channel": "pauli", "pauli_probs": {"X*": 0.1, "Z": 0.1}}, "mixes"),
    ({"channel": "pauli", "pauli_probs": {"Z,Z": 0.1}}, "1 word|one word|2 words|two words|comma"),
    ({"channel": "dep", "p": 0.1, "pauli_probs": {"X": 0.1}}, "unknown key"),
])
def test_bad_pauli_channels_are_refused(entry, match):
    with pytest.raises(NoiseModelError, match=match):
        NoiseModel.from_dict({"dimension": 5, "gates": {"H": entry}})


def test_pauli_channel_arguments_are_checked():
    with pytest.raises(NoiseModelError, match="no p"):
        Channel("pauli", 0.1, pauli_probs={"X": 0.1})
    with pytest.raises(NoiseModelError, match="pauli_probs belongs"):
        Channel("dep", 0.1, pauli_probs={"X": 0.1})
    with pytest.raises(NoiseModelError, match="single-qudit"):
        NoiseModel(3, idle=IdleNoise({"default": Channel("pauli", None, True, {"Z,Z": 0.1})}))
    with pytest.raises(NoiseModelError, match="gates.CNOT pauli_probs"):
        NoiseModel(3, gates={"CNOT": GateNoise(Channel("pauli", None, True, {"Z": 0.1}), "after")})
    assert Channel("pauli", pauli_probs={"X": 0.25, "Z": 0.5}).p == 0.75
    quiet = NoiseModel(3, gates={"H": GateNoise(Channel("pauli", pauli_probs={}), "after")})
    c = Circuit(1, 3)
    c.add_gate("H", 0)
    assert [op.name for op in quiet.apply(c).operations] == ["H"]


# -- biased_circuit_level --------------------------------------------------------------------------

def _class_mask(key: str) -> int:
    """The coordinates of a class key as a mask: bit j for coordinate j of (x1, z1, x2, z2)."""
    mask, j = 0, 0
    for word in key.split(","):
        if word != "I":
            mask |= ("X*" in word) << j | ("Z*" in word) << (j + 1)
        j += 2
    return mask


def _surface(q, L=3, rounds=2):
    return Experiment.create("ler", q, rounds=rounds).build(surface_code(L, q))


@pytest.mark.parametrize("q", [3, 5, *LARGE_Q])
@pytest.mark.parametrize("two_qudit", ["independent", "N2"])
def test_biased_model_at_bias_1_has_the_mechanisms_of_circuit_level(q, two_qudit):
    clean = _surface(q)
    biased = DetectorErrorModel.from_circuit(
        NoiseModel.biased_circuit_level(q, 2e-3, 1, two_qudit=two_qudit).apply(clean))
    plain = DetectorErrorModel.from_circuit(NoiseModel.circuit_level(q, 2e-3, two_qudit=two_qudit).apply(clean))
    assert len(biased.mechanisms) == len(plain.mechanisms)
    for a, b in zip(biased.mechanisms, plain.mechanisms):
        assert a.table is None and b.table is None
        assert a.generators == b.generators
        assert a.probability == pytest.approx(b.probability, rel=1e-12, abs=0)


@pytest.mark.parametrize("q", [3, 5, *LARGE_Q])
@pytest.mark.parametrize("bias", [10, 1000, math.inf])
@pytest.mark.parametrize("axis", ["Z", "X"])
def test_biased_class_weights_follow_the_definition(q, bias, axis):
    p = 3e-3
    # The letters of the other kind: a class with one of them is outside the classes of the axis.
    x_letters = 0b0101 if axis == "Z" else 0b1010
    for two_qudit, num_qudits in (("independent", 1), ("N2", 2)):
        model = NoiseModel.biased_circuit_level(q, p, bias, two_qudit=two_qudit, axis=axis)
        weights = dict(model.gates["CNOT"].channel.pauli_probs)
        total = sum(Fraction(w) for w in weights.values())
        non_z = sum(Fraction(w) for key, w in weights.items() if _class_mask(key) & x_letters)
        q2 = Fraction(q) ** num_qudits
        expected_non_z = Fraction(0) if math.isinf(bias) else Fraction(p) * q2 / ((q2 + 1) * Fraction(bias))
        # Each weight is its exact value rounded once, so the sums agree to a few units in the last place.
        assert abs(total - Fraction(p)) <= Fraction(p) * Fraction(1, 2**50)
        assert abs(non_z - expected_non_z) <= Fraction(p) * Fraction(1, 2**50)
        # Every Pauli of the axis has one rate and every other Pauli another: the class weight over
        # its Pauli count depends only on whether the class has a letter of the other kind.
        rates = {}
        for key, w in weights.items():
            letters = _class_mask(key).bit_count()
            rates.setdefault(bool(_class_mask(key) & x_letters), set()).add(
                float(Fraction(w) / Fraction(q - 1) ** letters))
        for values in rates.values():
            assert max(values) <= min(values) * (1 + 2**-48)
    # The ratio of the classes of the axis to the rest is about bias - 1 at large q.
    if q > 10**6 and not math.isinf(bias):
        one = dict(NoiseModel.biased_circuit_level(q, p, bias, axis=axis).gates["I"].channel.pauli_probs)
        biased, other = ("Z*", "X*") if axis == "Z" else ("X*", "Z*")
        assert one[biased] / (one[other] + one["X*Z*"]) == pytest.approx(bias - 1, rel=1e-5)
    # The two axes give the same weights with X and Z swapped.
    mirror = NoiseModel.biased_circuit_level(q, p, bias, two_qudit="N2", axis="Z" if axis == "X" else "X")
    assert {_swap_letters(key): w for key, w in weights.items()} == dict(mirror.gates["CNOT"].channel.pauli_probs)


def _swap_letters(key: str) -> str:
    """The class key with X* and Z* swapped on every qudit, such as 'X*,Z*' for 'Z*,X*'."""
    words = []
    for word in key.split(","):
        swapped = ("X*" if "Z*" in word else "") + ("Z*" if "X*" in word else "")
        words.append(swapped or "I")
    return ",".join(words)


@pytest.mark.parametrize("q", [3, 5, 7, *LARGE_Q])
def test_biased_models_compile_to_exact_subgroup_mechanisms(q):
    clean = _surface(q, rounds=1)
    for two_qudit, axis in itertools.product(("independent", "N2"), ("Z", "X")):
        for bias in (1, 10, 100, 1000):
            for p in (1e-4, 1e-3, 1e-2):
                noisy = NoiseModel.biased_circuit_level(q, p, bias, two_qudit=two_qudit, axis=axis).apply(clean)
                dem = DetectorErrorModel.from_circuit(noisy)
                assert dem.mechanisms and all(m.table is None for m in dem.mechanisms)
                assert not dem.approximate


def test_biased_circuit_level_refusals():
    with pytest.raises(NoiseModelError, match="at least 1"):
        NoiseModel.biased_circuit_level(3, 1e-3, 0.5)
    with pytest.raises(NoiseModelError, match="at least 1"):
        NoiseModel.biased_circuit_level(3, 1e-3, float("nan"))
    with pytest.raises(NoiseModelError, match="at least 1"):
        NoiseModel.biased_circuit_level(3, 1e-3, True)
    with pytest.raises(NoiseModelError, match="two_qudit"):
        NoiseModel.biased_circuit_level(3, 1e-3, 10, two_qudit="both")
    with pytest.raises(NoiseModelError, match="axis"):
        NoiseModel.biased_circuit_level(3, 1e-3, 10, axis="Y")
    with pytest.raises(NoiseModelError, match="X part"):
        NoiseModel.biased_circuit_level(2, 0.6, 1000, axis="X")
    with pytest.raises(NoiseModelError, match="between 0 and 1"):
        NoiseModel.biased_circuit_level(3, 1.5, 10)
    # The Z part fills the Z-only Paulis of one qudit at p (1 - 1/bias) = 1 - 1/d.
    with pytest.raises(NoiseModelError, match="Z part"):
        NoiseModel.biased_circuit_level(2, 0.6, 1000)
    with pytest.raises(NoiseModelError, match="depolarizing part"):
        NoiseModel.biased_circuit_level(2, 0.8, 1)
    # Up to those limits the model compiles: here the one-qudit Z part is just below 1/2.
    c = Circuit(1, 2)
    c.add_gate("I", 0)
    c.add_gate("M", 0)
    DetectorErrorModel.from_circuit(NoiseModel.biased_circuit_level(2, 0.49, 1000).apply(c))


def _gate_noise_only(model):
    """The model's I and SUM channels, without the shift before M and after RESET."""
    return NoiseModel(model.dimension, gates={g: model.gates[g] for g in ("I", "CNOT", "CNOT_INV")})


def _compiles(model) -> bool:
    c = Circuit(2, model.dimension)
    c.add_gate("I", 0)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("DETECTOR", expr="rec[-2]")
    try:
        DetectorErrorModel.from_circuit(_gate_noise_only(model).apply(c))
    except ValueError:
        return False
    return True


def test_a_model_within_rounding_of_a_limit_is_refused_as_from_circuit_refuses_it():
    # The exact weights are below full mixing, and the rounded ones are not.
    with pytest.raises(NoiseModelError, match="within rounding of a limit"):
        NoiseModel.biased_circuit_level(2, 0.5254006293053956, 6.894850556501645)


@pytest.mark.parametrize("axis", ["Z", "X"])
def test_the_constructor_accepts_what_from_circuit_compiles_at_the_limit(axis):
    # Bisect p to the last value the constructor accepts, where rounding decides, and compile it.
    rng = np.random.default_rng(3)
    for _ in range(12):
        d = int(rng.choice([2, 3, 5]))
        bias = float(np.exp(rng.uniform(0, math.log(1000))))
        two_qudit = str(rng.choice(["independent", "N2"]))
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            try:
                NoiseModel.biased_circuit_level(d, mid, bias, two_qudit=two_qudit, axis=axis)
                lo = mid
            except NoiseModelError:
                hi = mid
        for p in (lo, math.nextafter(lo, 0), math.nextafter(math.nextafter(lo, 0), 0)):
            assert _compiles(NoiseModel.biased_circuit_level(d, p, bias, two_qudit=two_qudit, axis=axis)), \
                (d, p, bias, two_qudit)


def test_tables_are_checked_again_after_the_dimension_changes():
    model = NoiseModel(3, gates={"H": GateNoise(Channel("pauli", pauli_probs={"X2": 0.1}), "after")})
    c = Circuit(1, 3)
    c.add_gate("H", 0)
    model.apply(c)
    model.dimension = 2
    with pytest.raises(NoiseModelError, match="X2"):
        model.validate()
    c2 = Circuit(1, 2)
    c2.add_gate("H", 0)
    with pytest.raises(NoiseModelError, match="X2"):
        model.apply(c2)
    model.dimension = 3
    model.validate()
    assert [op.params for op in model.apply(c).operations][1] == {"pauli_probs": {(2, 0): 0.1}}


def _z_sensitive_circuit(q):
    """A small circuit whose detectors see Z errors (X-basis readout) and X errors (Z-basis readout)."""
    c = Circuit(4, q)
    c.add_gate("RESET", [0, 1, 2, 3])
    c.add_gate("H", [0, 1])
    c.add_gate("TICK")
    c.add_gate("I", [0, 1, 2, 3])
    c.add_gate("TICK")
    c.add_gate("CNOT", [0, 2], [1, 3])
    c.add_gate("TICK")
    c.add_gate("CNOT_INV", 1, 0)
    c.add_gate("TICK")
    c.add_gate("H_INV", [0, 1])
    c.add_gate("M", [0, 1, 2, 3])
    for k in range(1, 5):
        c.add_gate("DETECTOR", expr=f"rec[-{k}]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-4] + rec[-2]")
    return c


@pytest.mark.parametrize("two_qudit", ["independent", "N2"])
def test_frame_simulator_and_dem_sampler_agree_on_a_biased_circuit(two_qudit):
    q = 3
    model = NoiseModel.biased_circuit_level(q, 0.05, 10, two_qudit=two_qudit)
    circuit = model.apply(_z_sensitive_circuit(q))
    dem = DetectorErrorModel.from_circuit(circuit)
    shots = 100_000
    random.seed(7)
    np.random.seed(7)
    _, (frame_det, frame_obs) = Program(circuit).simulate(shots=shots + 1, raw_detector_output=True)
    frame = np.hstack([np.ascontiguousarray(frame_det.T), np.ascontiguousarray(frame_obs.T)])
    det, obs = dem.sample(shots, seed=7)
    sampled = np.hstack([det, obs])
    assert frame.shape == sampled.shape
    # The detectors on qudits 0 and 1 read X-basis outcomes, so the Z part fires them often.
    assert (sampled[:, 2:4] != 0).mean() > 0.05
    # Each target, and each pair of targets, has the same value counts in both samples.
    width = frame.shape[1]
    for a in range(width):
        for b in range(a, width):
            keys = [values[:, a] * q + values[:, b] for values in (frame, sampled)]
            counts = [np.bincount(k, minlength=q * q) for k in keys]
            pooled = (counts[0] + counts[1]) / (2 * shots)
            for value in range(q * q):
                sigma = math.sqrt(2 * shots * pooled[value] * (1 - pooled[value])) + 1.0
                assert abs(int(counts[0][value]) - int(counts[1][value])) < 5.5 * sigma, (a, b, value)


@pytest.mark.parametrize("q", [3, 1000003])
def test_union_find_decodes_a_biased_surface_code(q):
    clean = _surface(q, L=3, rounds=3)
    dem = DetectorErrorModel.from_circuit(NoiseModel.biased_circuit_level(q, 2e-3, 100).apply(clean))
    decoder = QuditUnionFindDecoder()
    settings = decoder.resolved_params(dem)
    assert settings["edges"] == "generators" and "approximate_tables" not in settings
    compiled = decoder.compile_decoder_for_dem(dem)
    assert compiled.approximate_tables is False
    det, obs = dem.sample(2000, seed=11)
    predicted = compiled.decode_shots(det)
    assert predicted.shape == obs.shape
    failures = np.any((predicted - obs) % q != 0, axis=1).mean()
    assert failures < 0.02
    assert np.array_equal(predicted, compiled.decode_shots(det))


def test_surface_biased_study_builds():
    study = STUDIES["surface_biased"]
    codes = list(study.codes())
    q, n = min(c.dimension for c in codes), min(c.n for c in codes)
    points = study.points(where={"q": [q], "n": [n]})
    assert points
    point = points[0]
    assert point.task.json_metadata["noise"] == "circuit_biased_x_independent"
    dem = point.task.dem()
    assert dem.mechanisms and all(m.table is None for m in dem.mechanisms)


def test_surface_biased_sees_the_bias():
    # The study's X bias moves the gate noise onto shifts, which the Z-basis memory counts, so its
    # logical error rate differs from circuit_level's at the same p by many standard errors
    # (about 0.07 against 0.05 here, with a standard error of the difference near 0.0023).
    q, p, shots = 3, 0.011, 20_000
    clean = _surface(q, L=3, rounds=3)
    rates = []
    for model in (STUDIES["surface_biased"].noise(q, p), NoiseModel.circuit_level(q, p)):
        dem = DetectorErrorModel.from_circuit(model.apply(clean))
        det, obs = dem.sample(shots, seed=5)
        predicted = QuditUnionFindDecoder().compile_decoder_for_dem(dem).decode_shots(det)
        rates.append(np.any((predicted - obs) % q != 0, axis=1).mean())
    sigma = math.sqrt(sum(r * (1 - r) / shots for r in rates))
    assert rates[0] - rates[1] > 5 * sigma, (rates, sigma)


@pytest.mark.parametrize("q", [3, 2147483629])
def test_building_a_biased_circuit_is_near_linear(q):
    model = NoiseModel.biased_circuit_level(q, 1e-3, 100, two_qudit="N2")
    sizes, times = [], []
    for L in (7, 11, 15, 19):
        clean = _surface(q, L=L, rounds=L)
        best = math.inf
        for _ in range(3):
            start = time.perf_counter()
            noisy = model.apply(clean)
            best = min(best, time.perf_counter() - start)
        sizes.append(len(noisy.operations))
        times.append(best)
    exponent = np.polyfit(np.log(sizes), np.log(times), 1)[0]
    assert exponent < 1.3, (sizes, times)


# -- models without "pauli" channels build what they built before -----------------------------------

def _digest(circuit) -> str:
    h = hashlib.sha256()
    for op in circuit.operations:
        items = [(k, type(v).__name__, repr(v)) for k, v in op.params.items()]
        h.update(repr((op.name, op.qudit_index, op.target_index, items)).encode())
    return h.hexdigest()[:16]


# Digests of the operations (names, qudits, parameter names, types and values) built before
# "pauli" channels were added.
BEFORE = {
    "lacross_cc/q2": "98d22679f146e808", "lacross_cc/q3": "0440edaac14229dd",
    "lacross_cc/q5": "f86b199aad8d7893", "lacross_circuit/q3": "49fbbb6feb532a94",
    "lacross_phenom/q2": "624019571dc3d3c2", "lacross_phenom/q3": "227fb98735966bf3",
    "lacross_phenom/q5": "5eaa26de8a55d975", "rep_phenom/q2": "780b2aa370b018c1",
    "rep_phenom/q3": "0e44facf8c665ffc", "rep_phenom/q5": "4555a666c0915e98",
    "rep_phenom/q7": "47aa49a1f3fd4fa6", "surface_cc/q2": "5bf9ee0128114ea7",
    "surface_cc/q3": "2816814dd711f408", "surface_cc/q5": "7444db76ac766b19",
    "surface_circuit/q2": "c93b1c7983363fba", "surface_circuit/q3": "3e67ad4e570bbff7",
    "surface_circuit/q5": "de2ade396f650307", "surface_circuit_n2/q2": "a22d5abdbbc29e01",
    "surface_circuit_n2/q3": "6e46cf7184b9be2b", "surface_circuit_n2/q5": "1b4e8712491648ae",
    "surface_phenom/q2": "5c0e64feb68fe3a3", "surface_phenom/q3": "67a60a5abc86e36f",
    "surface_phenom/q5": "a4feb56a52f18328",
}
CIRCUIT_LEVEL_BEFORE = {
    ("independent", 3): "3e67ad4e570bbff7", ("independent", 5): "de2ade396f650307",
    ("independent", 65537): "aa737305c504f463", ("N2", 3): "892656e7c9ee7fd8",
    ("N2", 5): "7923a40296c61d07", ("N2", 65537): "0b049d8282f5c7b9",
}


def test_existing_studies_build_the_circuits_they_built_before():
    got = {}
    for name in {key.split("/")[0] for key in BEFORE}:
        study = STUDIES[name]
        seen = set()
        for code in study.codes():
            if code.dimension in seen or code.n > 400:
                continue
            seen.add(code.dimension)
            ps = study.ps(code) if callable(study.ps) else study.ps
            clean = Experiment.create(study.experiment, code.dimension, **study.experiment_params).build(code)
            got[f"{name}/q{code.dimension}"] = _digest(study.noise(code.dimension, ps[0]).apply(clean))
    assert got == BEFORE


@pytest.mark.parametrize("two_qudit, q", sorted(CIRCUIT_LEVEL_BEFORE))
def test_circuit_level_builds_the_circuits_it_built_before(two_qudit, q):
    clean = Experiment.create("ler", q, rounds=3).build(surface_code(3, q))
    model = NoiseModel.circuit_level(q, 0.003, two_qudit=two_qudit)
    assert _digest(model.apply(clean)) == CIRCUIT_LEVEL_BEFORE[two_qudit, q]
    entry = {"channel": "dep", "when": "after", "two_qudit_channel": two_qudit == "N2"}
    if two_qudit == "independent":
        entry["single_qudit_noise_gate_target"] = "both"
    entry["p"] = 0.003
    assert model.to_dict()["gates"]["CNOT"] == entry
    assert list(model.to_dict()["gates"]["CNOT"]) == list(entry)
