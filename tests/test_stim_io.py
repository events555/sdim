"""
Tests of sdim.stim_io: Stim circuit text in and out of sdim at q = 2.

1. Every entry of the Clifford tables acts as Stim's gate, as a unitary up to a global phase.
2. On random noisy Clifford circuits with every kind of measurement, reset and noise the reader takes,
   the exact law of the detectors and observables of sdim's DEM equals the law of Stim's DEM. Both
   laws are computed exactly by convolution over all outcomes, so a single wrong sign, record or
   channel shows.
3. `to_stim` writes back text whose law, in Stim, is the same.
4. Refusals, coordinates, OUTPUT_QUBITS, DECISION and REPEAT.
"""
import random
import re

import numpy as np
import pytest

from sdim import Circuit
from sdim.dem import DetectorErrorModel
from sdim.stim_io import ONE_QUBIT, TWO_QUBIT, StimInfo, from_stim, read_stim, to_stim

stim = pytest.importorskip("stim")

_H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
_GATES1 = {"H": _H, "P": np.diag([1, 1j]), "P_INV": np.diag([1, -1j]), "X": np.array([[0, 1], [1, 0]]),
           "Z": np.diag([1, -1])}


def _on(u, qubit, n):
    """The matrix of a one-qubit gate on `qubit` of n, little endian (qubit 0 is the lowest bit)."""
    out = np.eye(1)
    for k in reversed(range(n)):
        out = np.kron(out, u if k == qubit else np.eye(2))
    return out


def _two(name, a, b, n):
    dim = 2 ** n
    m = np.zeros((dim, dim), dtype=complex)
    for s in range(dim):
        x, y = (s >> a) & 1, (s >> b) & 1
        if name == "CNOT":
            m[s ^ (x << b), s] = 1
        elif name == "CZ":
            m[s, s] = -1 if x and y else 1
        else:
            t = s & ~((1 << a) | (1 << b)) | (y << a) | (x << b)
            m[t, s] = 1
    return m


def _word_unitary(word, n):
    u = np.eye(2 ** n, dtype=complex)
    for g, qs in word:
        qs = (qs,) if isinstance(qs, int) else qs
        step = _on(_GATES1[g], qs[0], n) if len(qs) == 1 else _two(g, qs[0], qs[1], n)
        u = step @ u
    return u


def _equal_up_to_phase(a, b):
    k = np.unravel_index(np.argmax(np.abs(b)), b.shape)
    phase = a[k] / b[k]
    return abs(abs(phase) - 1) < 1e-6 and np.allclose(a, phase * b, atol=1e-6)


@pytest.mark.parametrize("text", ["SPP !Y1*Z0", "SPP X0*Y2", "SPP !X0", "SPP_DAG !Y1*Z0", "SPP_DAG Z2*X1"])
def test_spp_read_from_stim_is_stims_gate(text):
    from sdim.unitary import generate_pauli_rotation_matrix
    op = [op for op in from_stim(text + "\nI 2").operations if "PP" in op.name][0]
    ours = generate_pauli_rotation_matrix(2, op.params["pauli"], 3, op.name)
    theirs = stim.Circuit(text + "\nI 2").to_tableau().to_unitary_matrix(endian="big")
    assert _equal_up_to_phase(theirs, ours)


@pytest.mark.parametrize("name", sorted(ONE_QUBIT))
def test_one_qubit_table_is_stims_gate(name):
    target = stim.Tableau.from_named_gate(name).to_unitary_matrix(endian="little")
    assert _equal_up_to_phase(_word_unitary(ONE_QUBIT[name], 1), target)


@pytest.mark.parametrize("name", sorted(TWO_QUBIT))
def test_two_qubit_table_is_stims_gate(name):
    target = stim.Tableau.from_named_gate(name).to_unitary_matrix(endian="little")
    assert _equal_up_to_phase(_word_unitary(TWO_QUBIT[name], 2), target)


def _law_from_stim(text: str) -> np.ndarray:
    dem = stim.Circuit(text).detector_error_model()
    nd, no = dem.num_detectors, dem.num_observables
    law = np.zeros(1 << (nd + no))
    law[0] = 1.0
    for instr in dem.flattened():
        if instr.type != "error":
            continue
        p = instr.args_copy()[0]
        mask = 0
        for t in instr.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id():
                mask ^= 1 << (nd + t.val)
        law = (1 - p) * law + p * law[np.arange(law.size) ^ mask]
    return law


def _law_from_sdim(circuit: Circuit) -> np.ndarray:
    lines = DetectorErrorModel.from_circuit(circuit).to_lines()
    nd, no = lines.num_detectors, lines.num_observables
    law = np.zeros(1 << (nd + no))
    law[0] = 1.0
    for m in lines.mechanisms:
        flip = m.probability / 2          # a line adds a uniform multiple of its vector, 0 included
        for g in m.generators:
            mask = 0
            for j, c in g.items():
                if c % 2:
                    mask ^= 1 << j
            law = (1 - flip) * law + flip * law[np.arange(law.size) ^ mask]
    return law


_SINGLE = sorted(set(ONE_QUBIT) - {"I"})
_DOUBLE = sorted(set(TWO_QUBIT) - {"II"})


def _random_text(rng: random.Random, n: int) -> str:
    """
    A random noisy Clifford circuit whose detectors are deterministic: a random Clifford U, checks of
    random stabilizers of U|0> by every kind of measurement, noise between them, then U^-1 and a
    measurement of every qubit, each a detector or an observable.
    """
    unitary = stim.Circuit()
    for _ in range(4 * n):
        if rng.random() < 0.5:
            unitary.append(rng.choice(_SINGLE), [rng.randrange(n)])
        else:
            a, b = rng.sample(range(n), 2)
            unitary.append(rng.choice(_DOUBLE), [a, b])
    tableau = unitary.to_tableau()
    lines = [f"R {' '.join(map(str, range(n)))}", str(unitary)]
    noise = ["X_ERROR", "Y_ERROR", "Z_ERROR", "DEPOLARIZE1"]
    for _ in range(3):
        k = rng.randrange(n)
        stab = tableau.z_output(k)          # a stabilizer of U|0>
        support = [q for q in range(n) if stab[q]]
        letters = {q: "_XYZ"[stab[q]] for q in support}
        inverted = stab.sign == -1
        kind = rng.choice(["MPP", "single", "pair"])
        p = rng.choice([0.0, 0.03])
        arg = f"({p})" if p else ""
        if kind == "single" and len(support) == 1:
            q = support[0]
            name = {"X": "MX", "Y": "MY", "Z": "M"}[letters[q]]
            lines.append(f"{name}{arg} {'!' if inverted else ''}{q}")
        else:
            product = "*".join(f"{letters[q]}{q}" for q in support)
            lines.append(f"MPP{arg} {'!' if inverted else ''}{product}")
        lines.append("DETECTOR rec[-1]")
        q = rng.randrange(n)
        lines.append(f"{rng.choice(noise)}({rng.choice([0.01, 0.05])}) {q}")
        if n >= 2:
            a, b = rng.sample(range(n), 2)
            if rng.random() < 0.5:
                lines.append(f"DEPOLARIZE2(0.02) {a} {b}")
            else:
                lines.append(f"E(0.02) X{a} Z{b}")
    lines.append(str(unitary.inverse()))
    order = list(range(n))
    rng.shuffle(order)
    for i, q in enumerate(order):
        kind = rng.choice(["M", "MR", "M(0.02)"])
        lines.append(f"{kind} {q}")
        if i == 0:
            lines.append("OBSERVABLE_INCLUDE(0) rec[-1]")
        else:
            lines.append("DETECTOR rec[-1]")
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("seed", range(12))
def test_random_noisy_circuits_have_stims_law(seed):
    rng = random.Random(seed)
    text = _random_text(rng, rng.choice([2, 3, 4]))
    circuit = from_stim(text)
    np.testing.assert_allclose(_law_from_sdim(circuit), _law_from_stim(text), rtol=0, atol=1e-12)


@pytest.mark.parametrize("seed", range(6))
def test_written_text_has_the_same_law(seed):
    rng = random.Random(100 + seed)
    text = _random_text(rng, rng.choice([2, 3]))
    written = to_stim(from_stim(text))
    np.testing.assert_allclose(_law_from_stim(written), _law_from_stim(text), rtol=0, atol=1e-12)


def test_correlated_error_chains_and_pauli_channels():
    text = """
    R 0 1 2
    H 0
    CX 0 1 0 2
    PAULI_CHANNEL_1(0.01, 0.02, 0.03) 0
    E(0.02) X0 Y1
    ELSE_CORRELATED_ERROR(0.03) Z0
    ELSE_CORRELATED_ERROR(0.01) X1 X0
    E(0.04) X0 X1 Z2
    CX 0 2 0 1
    H 0
    M 0 1 2
    DETECTOR rec[-3]
    DETECTOR rec[-2]
    DETECTOR rec[-1]
    """
    circuit = from_stim(text)
    # Tables have no exact line split, and Stim's DEM refuses ELSE chains, so compare samples: sdim's
    # DEM sampler (exact) against Stim's detector sampler, cell by cell over the 8 outcomes.
    shots = 400_000
    det, _ = DetectorErrorModel.from_circuit(circuit).sample(shots, seed=3)
    ours = np.bincount(det[:, 0] + 2 * det[:, 1] + 4 * det[:, 2], minlength=8) / shots
    theirs_det = stim.Circuit(text).compile_detector_sampler(seed=5).sample(shots).astype(np.int64)
    theirs = np.bincount(theirs_det[:, 0] + 2 * theirs_det[:, 1] + 4 * theirs_det[:, 2], minlength=8) / shots
    # Two-sample z bound of 5 on each of 8 cells: a false alarm with probability below 1e-5.
    pooled = (ours + theirs) / 2
    sigma = np.sqrt(pooled * (1 - pooled) * 2 / shots) + 1e-12
    assert np.all(np.abs(ours - theirs) < 5 * sigma + 1e-9)


def test_flat_coordinates_do_not_buffer_numbered_instructions():
    import tracemalloc

    text = "SHIFT_COORDS(1)\n" * 10_000 + "M 0\nDETECTOR(2) rec[-1]\n"
    from_stim("M 0\nDETECTOR(2) rec[-1]\n")
    tracemalloc.start()
    try:
        _, info = from_stim(text, return_info=True)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert info.detector_coords == [(10_002.0,)]
    assert peak < 1 << 20  # Split lines fit, but a second list of numbered pairs does not.


def test_repeat_stages_plain_gates_without_empty_parameter_dicts(monkeypatch):
    import tracemalloc

    calls = 0

    def record(self, *args, **kwargs):
        nonlocal calls
        assert args == ("H", 0) and not kwargs
        calls += 1

    # Measure just parsing and replay, not the storage of the final circuit.
    from_stim("H 0")
    monkeypatch.setattr(Circuit, "add_gate", record)
    tracemalloc.start()
    try:
        from_stim("REPEAT 10000 {\nH 0\n}\n")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert calls == 10_000
    assert peak < 1 << 20


def test_plain_headers_avoid_general_instruction_match(monkeypatch):
    import sdim.stim_io as io

    pattern = io._INSTRUCTION
    matched = []

    class Matches:
        def match(self, line):
            matched.append(line)
            return pattern.match(line)

    monkeypatch.setattr(io, "_INSTRUCTION", Matches())
    text = "h  0 # {\ntick\nREPEAT 2 {\nT_DAG 0\n}\nM(0.1) 0\nDETECTOR rec[-1]"
    circuit, info = from_stim(text, return_info=True)
    assert matched == ["M(0.1) 0"]
    assert [op.name for op in circuit.operations[:4]] == ["H", "TICK", "T_INV", "T_INV"]
    assert info.num_measurements == info.num_detectors == 1


@pytest.mark.parametrize("text, message", [
    ("h 0\n# comment\nH() 0", "line 3: H takes no arguments"),
    ("H 0\nT_DAG sweep[1]", "line 2: T_INV: sweep[k] targets are refused (sdim has no sweep bits)"),
    ("H(- 0", "line 1: expected a qubit index, got '(-'"),
    ("H\u00e9 1", "line 1: expected a qubit index, got '\u00e9'"),
    ("X_ERROR(bad) 0", "line 1: bad arguments (bad)"),
    ("M(nan) 0", "line 1: M: a probability must lie in [0, 1], not [nan]"),
    ("PAULI_CHANNEL_1(0,0,-1) 0", "line 1: PAULI_CHANNEL_1: a probability must lie in [0, 1], not [0.0, 0.0, -1.0]"),
    ("? 0\n# }\n}", "line 3: unmatched '}'"),
])
def test_plain_header_error_boundaries(text, message):
    with pytest.raises(ValueError) as exc:
        from_stim(text)
    assert str(exc.value) == message


def test_coordinates_output_qubits_decisions_and_repeat():
    text = """
    QUBIT_COORDS(1, 2) 0
    SHIFT_COORDS(0, 0, 1)
    R 0 1
    REPEAT 3 {
        M 0
        DETECTOR(1, 0, 0) rec[-1]
        SHIFT_COORDS(0, 0, 1)
    }
    DECISION(0) rec[-2]
    OUTPUT_QUBITS out 1 4
    """
    circuit, info = from_stim(text, return_info=True)
    assert isinstance(info, StimInfo)
    assert info.qubit_coords == {0: (1.0, 2.0)}
    assert info.detector_coords == [(1.0, 0.0, 1.0), (1.0, 0.0, 2.0), (1.0, 0.0, 3.0)]
    assert info.output_qubits == {"out": [1, 4]}
    assert info.decisions == {0: 1}
    assert info.num_measurements == 3 and info.num_detectors == 3 and info.ancilla is None
    assert circuit.num_qudits == 5
    out = [op.params for op in circuit.operations if op.name == "OUTPUT_QUBITS"]
    dec = [op.params for op in circuit.operations if op.name == "DECISION"]
    assert out == [{"name": "out", "qudits": (1, 4)}] and dec == [{"index": 0, "rec": -2}]
    written = to_stim(circuit)
    assert "OUTPUT_QUBITS out 1 4" in written and "DECISION(0) rec[-2]" in written
    assert to_stim(from_stim(written)) == written


@pytest.mark.parametrize("text, words", [
    ("H 0\nM sweep[0]\n", "sweep"),
    ("HERALDED_ERASE(0.1) 0\n", "heralded"),
    ("PAULI_EXPECTATION X0\n", "expectation"),
    ("IF rec[-1] {\nX 0\n}\n", "IF"),
    ("R 0 1 2\nE(0.1) X0\nELSE_CORRELATED_ERROR(0.1) X1 X2 Z0\nM 0\n", "chain"),
    ("M 0\nDETECTOR rec[-2]\n", "record"),
    ("M 0\nOBSERVABLE_INCLUDE(0) X0\n", "Pauli targets"),
])
def test_refusals(text, words):
    with pytest.raises(ValueError, match=words):
        from_stim(text)


def test_decimal_record_work(monkeypatch):
    import sdim.stim_io as io

    class NoMatch:
        def match(self, token):
            pytest.fail("decimal records need no regex match")

    monkeypatch.setattr(io, "_REC", NoMatch())
    reader = io._Reader(2)
    reader.records = 10000
    for offset in (10000, 501, 10, 9, 1):
        assert reader.record(f"rec[-{offset}]", 1) == -offset
    assert reader.record("rec[-00١٢]", 2) == -12
    reader.records = 1
    assert reader.record("rec[-1]", 3) == -1


def test_decimal_record_fallback():
    from sdim.stim_io import _Reader

    class Token(str):
        def startswith(self, prefix):
            pytest.fail("record subclasses must stay on the regex path")

    reader = _Reader(2)
    reader.records = 12
    assert reader.record(Token("rec[-12]"), 1) == -12
    assert reader.record("rec[-12]\n", 1) == -12
    for token in ("rec[-]", "rec[-²]", "rec[-1_2]", "rec[- 1]", "rec[-1]\n\n"):
        with pytest.raises(ValueError) as exc:
            reader.record(token, 2)
        assert str(exc.value) == f"line 2: expected a measurement record rec[-k], got {token!r}"
    for token in ("rec[-0]", "rec[-013]"):
        with pytest.raises(ValueError) as exc:
            reader.record(token, 3)
        assert str(exc.value) == f"line 3: {token} refers to a record that does not exist (12 so far)"


@pytest.mark.parametrize("d", [2, 3, 5])
def test_tiny_detector_work(monkeypatch, d):
    import sdim.stim_io as io

    calls = []
    record = io._Reader.record

    def traced(self, token, line):
        calls.append((token, line))
        return record(self, token, line)

    def reduce_terms(terms, dimension):
        pytest.fail("tiny detectors need no general expression reduction")

    monkeypatch.setattr(io._Reader, "record", traced)
    monkeypatch.setattr(io, "_expression", reduce_terms)
    text = ("MZ 0 1 2\nSHIFT_COORDS(2)\nDETECTOR(5)\nDETECTOR(1) rec[-１]\n"
            "DETECTOR rec[-1] rec[-3]\nDETECTOR rec[-02] rec[-2]\n")
    circuit, info = from_stim(text, dimension=d, return_info=True)
    assert calls == [(t, i) for i, line in enumerate(text.splitlines(), 1)
                     for t in line.split() if t.startswith("rec[")]
    assert [op.params["expr"] for op in circuit.operations if op.name == "DETECTOR"] == [
        "0", "rec[-1]", "rec[-3] + rec[-1]", "0" if d == 2 else "2*rec[-2]"]
    assert info.num_detectors == 4 and info.detector_coords == [(7.0,), (3.0,), (), ()]


@pytest.mark.parametrize("targets, message", [
    ("rec[-２] rec[-２]", "rec[-２] refers to a record that does not exist (1 so far)"),
    ("rec[-1] rec[-²]", "expected a measurement record rec[-k], got 'rec[-²]'"),
])
def test_tiny_detector_validation(targets, message):
    with pytest.raises(ValueError) as exc:
        from_stim(f"M 0\n# comment\nDETECTOR {targets}")
    assert str(exc.value) == f"line 3: {message}"


def test_detector_record_callbacks(monkeypatch):
    import sdim.stim_io as io

    events = []

    class Index(int):
        def __hash__(self):
            events.append("hash")
            return super().__hash__()

        def __del__(self):
            events.append("released")

    def record(self, token, line):
        events.append(token)
        return Index(0) if token == "rec[-1]" else 0

    monkeypatch.setattr(io._Reader, "record", record)
    circuit = from_stim("M 0 1\nDETECTOR rec[-1] rec[-2]")
    assert events[:4] == ["rec[-1]", "hash", "hash", "rec[-2]"]
    assert circuit.operations[-1].params["expr"] == "0"
    events.clear()
    circuit = from_stim("M 0 1\nDETECTOR rec[-2] rec[-1]", dimension=3)
    assert events[:4] == ["rec[-2]", "rec[-1]", "hash", "hash"]
    assert circuit.operations[-1].params["expr"] == "2*rec[0]"

    reader = io._Reader(2)
    monkeypatch.setattr(reader, "emit", lambda *a, **kw: events.append("emit"))
    monkeypatch.setattr(reader, "coords", lambda args: events.append("coords"))
    for targets in ("rec[-1]", "rec[-2] rec[-1]", "rec[-1] rec[-1]"):
        events.clear()
        reader.instruction("DETECTOR", [], targets, 1)
        assert events.index("emit") < events.index("coords")
        assert "released" not in events[:events.index("coords")]


def test_detector_custom_target_iterator():
    import sdim.stim_io as io

    class Targets(str):
        def split(self):
            return iter(super().split())

    reader = io._Reader(2)
    reader.records = 2
    reader.instruction("DETECTOR", [], Targets("rec[-1] rec[-2]"), 1)
    assert reader.ops == [("DETECTOR", None, None, {"expr": "rec[-2] + rec[-1]"})]


def test_odd_dimension_reads_the_qudit_instructions():
    text = """
    R 0 1
    H 0
    CX 0 1
    DEPOLARIZE2(0.01) 0 1
    X_ERROR(0.02) 1
    M 0 1
    DETECTOR rec[-1] rec[-1] rec[-2]
    """
    circuit = from_stim(text, dimension=5)
    assert circuit.dimension == 5
    detector = [op for op in circuit.operations if op.name == "DETECTOR"][0]
    assert detector.params["expr"] == "rec[-2] + 2*rec[-1]"
    with pytest.raises(ValueError, match="qubit instruction"):
        from_stim("SQRT_X 0\n", dimension=5)


def test_xtim_gates_and_feedback_round_trip():
    text = """R 0 1 2 3
H 0 1 2
T 0
T_DAG 1
CCZ 0 1 2
CS 0 1
CS_DAG 1 2
CH 0 3
M 0
CX rec[-1] 3
CZ rec[-1] 2
CY rec[-1] 1
MX 1 2 3
DETECTOR rec[-1]
"""
    circuit = from_stim(text)
    names = [op.name for op in circuit.operations]
    for name in ("T", "T_INV", "CCZ", "CS", "CS_INV", "CH", "FEEDBACK"):
        assert name in names
    ccz = [op for op in circuit.operations if op.name == "CCZ"][0]
    assert ccz.params["qudits"] == (0, 1, 2)
    feedback = [op.params for op in circuit.operations if op.name == "FEEDBACK"]
    assert [f["pauli"] for f in feedback] == ["X", "Z", "Y"] and {f["rec"] for f in feedback} == {-1}
    written = to_stim(circuit)
    assert "CX rec[-1] 3" in written and "CCZ 0 1 2" in written and "CS_DAG 1 2" in written
    assert to_stim(from_stim(written)) == written


def test_single_rotation_words_reach_add_gate_without_rebuilding_factors(monkeypatch):
    from sdim.stim_io import _Reader

    original = Circuit.add_gate
    calls = []

    def record(self, name, *, pauli):
        assert type(pauli) is str
        calls.append((name, pauli))
        return original(self, name, pauli=pauli)

    def unexpected(*args):
        pytest.fail("canonical rotation words need no factor tuples")

    monkeypatch.setattr(Circuit, "add_gate", record)
    monkeypatch.setattr(_Reader, "products", unexpected)
    _, info = from_stim("TPP !Y12*Z0\nSPP_DAG X3*!Y1\nTPP_DAG !X0\nSPP Z2", return_info=True)
    assert info.num_qubits == 13
    assert calls == [("TPP", "!Y12*Z0"), ("SPP_INV", "X3*!Y1"), ("TPP_INV", "!X0"), ("SPP", "Z2")]


def test_rotation_normalization_and_error_order():
    circuit = from_stim("TPP X00*!Y01\nSPP Z\u0662\nTPP_DAG X0 * Y1 Z2")
    assert [op.params["pauli"] for op in circuit.operations] == ["!X0*Y1", "Z2", "X0*Y1", "Z2"]
    for tail in ("*!!Y1", " !!Y1"):
        with pytest.raises(ValueError) as exc:
            from_stim("# comment\nSPP X0*Z0" + tail)
        assert str(exc.value) == "line 2: expected a Pauli target such as X3 or !Z1, got '!!Y1'"


def test_pauli_product_rotations_are_read_as_sdim_gates():
    text = "H 0 1\nTPP !Y1*Z0\nTPP_DAG X0\nSPP X0*Y2 !Z1\nSPP_DAG Y2\nMX 0 1\nM 2\nDETECTOR rec[-1]\n"
    circuit = from_stim(text)
    rotations = [(op.name, op.params["pauli"]) for op in circuit.operations if "PP" in op.name]
    assert rotations == [("TPP", "!Y1*Z0"), ("TPP_INV", "X0"), ("SPP", "X0*Y2"), ("SPP", "!Z1"),
                         ("SPP_INV", "Y2")]
    written = to_stim(circuit)
    for line in ("TPP !Y1*Z0", "TPP_DAG X0", "SPP X0*Y2", "SPP !Z1", "SPP_DAG Y2"):
        assert line in written.splitlines()
    assert to_stim(from_stim(written)) == written
    with pytest.raises(ValueError, match="one qubit twice"):
        from_stim("TPP X0*Z0\n")


def test_refusals_name_the_pauli_product_gate():
    from sdim.magic import MagicCircuitError, analyze
    with pytest.raises(MagicCircuitError, match=r"^NONCOMMUTING_T_GATES: (T \()?TPP\b.* at instruction 1"):
        analyze(from_stim("H 0\nTPP X0\nTPP Z0\nMX 0\nDETECTOR rec[-1]\n"))


@pytest.mark.parametrize("d", [3, 5])
def test_a_noisy_x_readout_keeps_the_state_at_odd_q(d):
    import sdim.magic as magic

    text = ("H 0\nZ 0\nZ_ERROR(0.1) 0\nMX 0\nDETECTOR rec[-1]\nMX(0.1) 0\nDETECTOR rec[-1]\nMX 0\n"
            "DETECTOR rec[-1]\n")
    assert magic.analyze(from_stim(text, d).without_noise()).reference.tolist() == [1, 1, 1]
    with pytest.raises(ValueError, match="inverted record"):
        from_stim("M !0\nM 0\nDETECTOR rec[-1]\n", d)


def _detector_means(text, shots=200_000):
    det, _ = DetectorErrorModel.from_circuit(from_stim(text)).sample(shots, seed=3)
    theirs = stim.Circuit(text).compile_detector_sampler(seed=3).sample(shots, separate_observables=True)[0]
    return det.mean(axis=0), theirs.mean(axis=0)


@pytest.mark.parametrize("text", [
    "X_ERROR(1) 0\nM 0\nDETECTOR rec[-1]\n",
    "X_ERROR(0.8) 0\nM(0.7) 0\nDETECTOR rec[-1]\n",
    "RX 0\nY_ERROR(0.9) 0\nMX(0.6) 0\nDETECTOR rec[-1]\n",
    "E(0.1) X0\nELSE_CORRELATED_ERROR(1) Y0\nM 0\nDETECTOR rec[-1]\n",
    "E(0.9) X0 X1\nM 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]\n",
    "E(1) X0 Z0\nM 0\nDETECTOR rec[-1]\n",
    "MPAD(0.7) 1\nDETECTOR rec[-1]\n",
    "MPP X0*X0 !X0*X0\nDETECTOR rec[-1]\nDETECTOR rec[-2]\n",
    "R 0 1\nH 0\nCX 0 1\nMPP(0.8) X0*X1*Z1*Z1\nDETECTOR rec[-1]\n",
])
def test_probabilities_above_one_half_and_repeated_qubits_are_stims(text):
    ours, theirs = _detector_means(text)
    assert np.all(np.abs(ours - theirs) < 0.01)


def test_qubits_named_only_by_zero_noise_are_kept():
    circuit, info = from_stim("X_ERROR(0) 1\nM(0.1) 0\nDETECTOR rec[-1]\n", return_info=True)
    assert circuit.num_qudits == 3 and info.ancilla == 2


def test_optional_stim_arguments():
    text = "I_ERROR(0.1,0.2) 0\nII_ERROR(0.3) 0 1\nMZ(0.5) 0\nMPP(0.1) X0*X1"
    _, info = from_stim(text, return_info=True)
    assert info.num_measurements == stim.Circuit(text).num_measurements == 2


def test_empty_stim_arguments_are_zero_not_absent():
    text = "QUBIT_COORDS(,1,) 0\nX_ERROR() 0\nM() 0\nDETECTOR() rec[-1]"
    _, info = from_stim(text, return_info=True)
    reference = stim.Circuit(text)
    assert list(info.qubit_coords[0]) == reference[0].gate_args_copy()
    assert list(info.detector_coords[0]) == reference[-1].gate_args_copy()


@pytest.mark.parametrize("text, words", [
    ("REPEAT 0 {\nM 0\n}", "line 1: REPEAT"),
    ("REPEAT 2 {\nREPEAT 00 {\nM 0\n}\n}", "line 2: REPEAT"),
    ("H(0.5) 0", "line 1: H takes no arguments"),
    ("H() 0", "line 1: H takes no arguments"),
    ("M 0\nCNOT(0) rec[-1] 1", "line 2: CX takes no arguments"),
    ("RZ(0.1) 0", "line 1: R takes no arguments"),
    ("SPP_DAG(0.1) X0", "line 1: SPP_INV takes no arguments"),
    ("T_DAG(1) 0", "line 1: T_INV takes no arguments"),
    ("CS(1) 0 1", "line 1: CS takes no arguments"),
    ("CCZ(1) 0 1 2", "line 1: CCZ takes no arguments"),
    ("CH(1) 0 1", "line 1: CH takes no arguments"),
    ("TPP(1) Z0", "line 1: TPP takes no arguments"),
    ("OUTPUT_QUBITS(1) r 0", "line 1: OUTPUT_QUBITS takes no arguments"),
    ("TICK(1)", "line 1: TICK takes no arguments"),
    ("REPEAT 2 {\nH 0\n", "not closed"),
    ("H 0\n}\n", "unmatched"),
    ("X_ERROR 0\nM 0\n", "one probability"),
    ("X_ERROR(1.5) 0\n", r"\[0, 1\]"),
    ("PAULI_CHANNEL_1(0.5,0.5,0.5) 0\n", "more than 1"),
    ("DEPOLARIZE1(0.8) 0\n", "full mixing"),
    ("H 0\nMPP X0*Z0*Y0\n", "anti-Hermitian"),
])
def test_malformed_text_is_refused(text, words):
    with pytest.raises(ValueError, match=words):
        from_stim(text)


def test_to_stim_writes_the_coordinates_of_its_info():
    stim = pytest.importorskip("stim")
    text = ("QUBIT_COORDS(0, 0) 0\nQUBIT_COORDS(1.5, 2) 1\nR 0 1\nX_ERROR(0.1) 0 1\nM 0 1\n"
            "DETECTOR(0, 1) rec[-1]\nSHIFT_COORDS(0, 1)\nDETECTOR(2, 0.5, 3) rec[-2]\nDETECTOR rec[-1] rec[-2]\n")
    circuit, info = from_stim(text, return_info=True)
    original, written = stim.Circuit(text), stim.Circuit(to_stim(circuit, info))
    assert written.get_detector_coordinates() == original.get_detector_coordinates()
    assert written.get_final_qubit_coordinates() == original.get_final_qubit_coordinates()
    bare = stim.Circuit(to_stim(circuit))
    assert bare.get_final_qubit_coordinates() == {}

    def errors(c):
        return [str(i) for i in c.detector_error_model() if i.type == "error"]

    assert errors(bare) == errors(written) == errors(original)


TAGGED = [
    ("H[tag] 0", "H 0"), ("H[] 0", "H 0"), ("  h[a b]\t0  # H[c]", "H 0"), ("H[t]#c", "H"), ("H[a#b{c}[] 0", "H 0"),
    ("H[a\\Cb\\B\\n\\r] 0", "H 0"), ("X_ERROR[t](0.1) 0", "X_ERROR(0.1) 0"), ("TICK[100ns]", "TICK"),
    ("REPEAT[a{] 2 {\nM[}] 0\nDETECTOR[d](1, 2) rec[-1]\n}", "REPEAT 2 {\nM 0\nDETECTOR(1, 2) rec[-1]\n}"),
    ("M 0\nCX[f] rec[-1] 1\nOBSERVABLE_INCLUDE[o](0) rec[-1]", "M 0\nCX rec[-1] 1\nOBSERVABLE_INCLUDE(0) rec[-1]"),
    ("MPP[p](0.1) X0*X1", "MPP(0.1) X0*X1"), ("QUBIT_COORDS[q](1) 3\nSHIFT_COORDS[s](1)", "QUBIT_COORDS(1) 3\nSHIFT_COORDS(1)"),
    ("E[a](0.1) X0\nELSE_CORRELATED_ERROR[b](0.1) Z0", "E(0.1) X0\nELSE_CORRELATED_ERROR(0.1) Z0"),
]


@pytest.mark.parametrize("tagged, plain", TAGGED)
def test_tags_have_no_effect(tagged, plain):
    assert stim.Circuit(tagged).without_tags() == stim.Circuit(plain)
    (circuit, info), (expected, expected_info) = (from_stim(t, return_info=True) for t in (tagged, plain))
    assert circuit == expected and info == expected_info


@pytest.mark.parametrize("text, words", [
    ("H 0\nH[tag]0", "line 2: expected a space after the tag of H, got '0'"),
    ("H[a]b] 0", "expected a space after the tag of H"), ("H[t][u] 0", "expected a space after the tag of H"),
    ("H [tag] 0", "expected a qubit index"), ("H[a\\xb] 0", "backslash"), ("H[a\\] 0", "backslash"),
    ("X_ERROR(0.1)[t] 0", "expected a qubit index"), ("X_ERROR[t] (0.1) 0", "takes one probability"),
    ("REPEAT 2 {\nREPEAT[t]2 {\nH 0\n}\n}", "line 2: expected a space after the tag of REPEAT"),
    ("DETECTOR[t]rec[-1]", "expected a space after the tag of DETECTOR"),
])
def test_malformed_tags_are_refused(text, words):
    with pytest.raises(ValueError):
        stim.Circuit(text)
    with pytest.raises(ValueError, match=re.escape(words)):
        from_stim(text)


@pytest.mark.parametrize("text, words", [
    ("S[T] 0", "S[T] stands for a gate that isn't Clifford, write T for it"),
    ("S_DAG[T] 0", "S_DAG[T] stands for a gate that isn't Clifford, write T_DAG for it"),
    ("SQRT_Z[T] 0", "write T for it"), ("SQRT_Z_DAG[T] 0", "write T_DAG for it"), ("s[T] 0", "write T for it"),
    ("SPP[T] X0*X1", "write TPP for it"), ("SPP_DAG[T] X0*X1", "write TPP_DAG for it"),
    ("I[R_Z(theta=0.3*pi)] 0", "I[R_Z(theta=0.3*pi)] stands for a gate that isn't Clifford"),
    ("I[R_X(theta=0.3*pi)] 0", "sdim reads no instruction for it"),
    ("I[R_Y(theta=0.3*pi)] 0", "sdim reads no instruction for it"),
    ("I[U3(theta=0.3*pi, phi=0.2*pi, lambda=0.1*pi)] 0", "sdim reads no instruction for it"),
    ("SPP[R_PAULI(theta=0.2*pi)] X0*X1", "sdim reads no instruction for it"),
    ("S[R_Z(theta=0.3*pi)] 0", "sdim reads no instruction for it"),
])
def test_a_tag_that_stands_for_another_gate_is_refused(text, words, tmp_path):
    stim.Circuit(text)
    for whole in ("H 0\n" + text, "TICK\nREPEAT 2 {\n" + text + "\n}"):
        line = whole.splitlines().index(text) + 1
        with pytest.raises(ValueError, match=re.escape(f"line {line}: ")) as error:
            from_stim(whole)
        assert words in str(error.value)
        (tmp_path / "a.stim").write_text(whole)
        with pytest.raises(ValueError, match=re.escape(f"line {line}: ")):
            read_stim(tmp_path / "a.stim")


@pytest.mark.parametrize("text", ["S[t] 0", "S[TT] 0", "I[T] 0", "H[T] 0", "S[R_Z] 0", "X[R_Z(theta=0.3*pi)] 0"])
def test_tags_next_to_those_have_no_effect(text):
    assert from_stim(text) == from_stim(str(stim.Circuit(text).without_tags()))


@pytest.mark.parametrize("text", ["T 0", "T_DAG 0", "TPP X0*X1", "TPP_DAG X0*X1"])
def test_the_gates_that_the_errors_name_are_read(text):
    assert len(from_stim(text).operations) == 1


def test_an_open_tag_is_refused():
    # Stim 1.16 itself reads on past the end of this text until memory ends, so it is not asked.
    with pytest.raises(ValueError, match=re.escape("line 1: the tag of H has no closing ']'")):
        from_stim("H[ab 0")


@pytest.mark.parametrize("text", [
    "I_ERROR(0.1) 0", "I_ERROR 3", "I_ERROR() 2", "I_ERROR(0.1, 0.2, 0.3) 0 4", "I_ERROR(0.1) 1 1", "I_ERROR",
    "II_ERROR(0.1) 0 1 2 5", "II_ERROR 0 1", "II_ERROR(0.1, 0.2) 6 1", "II_ERROR", "I_ERROR(0.5, 0.5) 0",
    "R 0\nI_ERROR[t](0.2) 7\nM(0.1) 0",
])
@pytest.mark.parametrize("d", [2, 3])
def test_identity_noise_counts_its_qubits(text, d):
    circuit, info = from_stim(text, dimension=d, return_info=True)
    assert info.num_qubits == stim.Circuit(text).num_qubits
    assert circuit.num_qudits == max(info.num_qubits + (info.ancilla is not None), 1)
    assert not any(op.name in ("N1", "N2") for op in circuit.operations if info.ancilla is None)


@pytest.mark.parametrize("text, words", [
    ("I_ERROR(2) 0", "must lie in [0, 1]"), ("II_ERROR(-0.1) 0 1", "must lie in [0, 1]"), ("I_ERROR(nan) 0", "[0, 1]"),
    ("I_ERROR(0.6, 0.6) 0", "more than 1"), ("II_ERROR(0.6, 0.6) 0 1", "more than 1"),
    ("II_ERROR(0.1) 0", "in pairs"), ("II_ERROR(0.1) 2 2", "twice"), ("I_ERROR(0.1) X0", "expected a qubit index"),
    ("I_ERROR(0.1) !0", "expected a qubit index"), ("M 0\nI_ERROR(0.1) rec[-1]", "expected a qubit index"),
    ("I_ERROR(0.1) 16777216", "above 16777215"),
])
def test_malformed_identity_noise_is_refused(text, words):
    with pytest.raises(ValueError):
        stim.Circuit(text)
    with pytest.raises(ValueError, match=re.escape(words)):
        from_stim(text)
