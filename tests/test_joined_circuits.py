"""
Circuits read from Stim text and then repeated or joined: every way to join them gives the detectors,
observables and controlled Paulis of the text written out, as in Stim.
"""
import copy
import pickle
import random
import warnings
import re

import numpy as np
import pytest

from sdim import Circuit, Program, magic
from sdim.circuit_io import read_circuit, write_circuit
from sdim.dem import DetectorErrorModel
from sdim.stim_io import from_stim, to_stim


def random_piece(rng: random.Random, q: int, n: int, feedback: bool) -> str:
    """
    Random text on qudits 0 .. n - 1 that keeps computational basis states, so that every detector is
    deterministic after any other such text. It names every qudit, so its circuits have equal widths.
    """
    lines = ["I " + " ".join(map(str, range(n)))]
    records = 0

    def some_records():
        return " ".join(f"rec[-{rng.randint(1, records)}]" for _ in range(rng.randint(1, 3)))

    for _ in range(rng.randint(4, 12)):
        a, b = rng.sample(range(n), 2)
        kind = rng.randrange(9)
        if kind == 0:
            lines.append(f"X_ERROR({rng.choice([0.01, 0.1])}) {a}")
        elif kind == 1:
            lines.append(f"DEPOLARIZE1(0.03) {a}\nDEPOLARIZE2(0.02) {a} {b}")
        elif kind == 2:
            lines.append(f"X {a}\nCX {a} {b}\nCZ {a} {b}")
        elif kind == 3:
            lines.append(rng.choice([f"R {a}", f"SWAP {a} {b}", f"S {a}", "TICK"]))
        elif kind == 4:
            lines.append(f"RX {a}\nZ_ERROR(0.05) {a}\n{rng.choice(['MX', 'MRX'])} {a}\nR {a}")
            records += 1
        elif kind == 5 and q == 2:
            lines.append(rng.choice([f"MPP(0.02) Z{a}*Z{b}", f"MZZ {a} !{b}", f"M !{a}", "MPAD(0.01) 1"]))
            records += 1
        elif kind == 6 and feedback and records:
            lines.append(f"{rng.choice(['CX', 'CZ'])} rec[-{rng.randint(1, records)}] {a}")
        else:
            lines.append(f"{rng.choice(['M', 'M(0.01)', 'MR', 'MR(0.04)'])} {a}")
            records += 1
        if records and rng.random() < 0.6:
            lines.append(f"DETECTOR {some_records()}")
        if records and rng.random() < 0.2:
            lines.append(f"OBSERVABLE_INCLUDE({rng.randrange(2)}) {some_records()}")
    return "\n".join(lines) + "\n"


def numbered(texts: list) -> str:
    """The texts written out, the observables of each one numbered after those of the texts before it."""
    out, first = [], 0
    for text in texts:
        used = [int(k) for k in re.findall(r"OBSERVABLE_INCLUDE\((\d+)\)", text)]
        out.append(re.sub(r"OBSERVABLE_INCLUDE\((\d+)\)", lambda m: f"OBSERVABLE_INCLUDE({first + int(m[1])})", text))
        first += max(used, default=-1) + 1
    return "".join(out)


def join(rng: random.Random, q: int, texts: list) -> tuple:
    """(circuit, texts in the order they were joined): the circuits of the texts joined in a random way."""
    way = rng.randrange(7)
    a, b = (from_stim(t, q) for t in texts[:2])
    s, t = texts[:2]
    k = rng.randint(2, 4)
    if way == 0:
        return a * k, [s] * k
    if way == 1:
        return k * a + b, [s] * k + [t]
    if way == 2:
        a += b
        return a, [s, t]
    if way == 3:
        a *= k
        a += b
        return a, [s] * k + [t]
    if way == 4:
        return (a + b) * k + a, [s, t] * k + [s]
    if way == 5:
        a += a
        return a + b.copy(), [s, s, t]
    return pickle.loads(pickle.dumps(a + b + a)), [s, t, s]


def mechanisms_of(circuit: Circuit) -> tuple:
    """
    (detectors, observables, [(P, rows)]) of the exact error model of a circuit without T gates,
    through sdim.dem or, with feedback, sdim.magic: with probability P a mechanism adds a uniform
    combination of its rows.
    """
    if any(op.name == "FEEDBACK" for op in circuit.operations):
        model = magic.to_dem(circuit)
        assert (model.table_index < 0).all()
        start = model.generator_ptr.tolist()
        rows = [[sorted(model.f(r).items()) for r in range(start[i], start[i + 1])]
                for i in range(model.num_mechanisms)]
        return model.num_detectors, model.num_observables, list(zip(model.probability.tolist(), rows))
    model = DetectorErrorModel.from_circuit(circuit)
    return model.num_detectors, model.num_observables, [(m.probability, [sorted(g.items()) for g in m.generators])
                                                        for m in model.mechanisms]


def flips(circuit: Circuit, observable_of: list) -> dict:
    """{symptom: probability} of independent flips at q = 2, observable i counted as L observable_of[i]."""
    detectors, _, mechanisms = mechanisms_of(circuit)
    found: dict = {}
    for probability, rows in mechanisms:
        symptoms = []
        for row in rows:
            symptom: set = set()
            for j, c in row:
                if c % 2:
                    symptom ^= {j if j < detectors else ("L", observable_of[j - detectors])}
            symptoms.append(symptom)
        # A uniform combination of k rows with probability P is the same as independent flips by each
        # of the 2^k - 1 sums of rows, with (1 - 2 p)^(2^(k - 1)) = 1 - P.
        k = len(symptoms)
        p = (1 - (1 - probability) ** (1 / 2 ** (k - 1))) / 2
        for chosen in range(1, 2 ** k):
            total: set = set()
            for i in range(k):
                if chosen >> i & 1:
                    total ^= symptoms[i]
            key = frozenset(total)
            old = found.get(key, 0.0)
            found[key] = p * (1 - old) + old * (1 - p)
    return {key: p for key, p in found.items() if key and p}


def stim_flips(text: str) -> dict:
    stim = pytest.importorskip("stim")
    found: dict = {}
    for instruction in stim.Circuit(text).detector_error_model().flattened():
        if instruction.type == "error":
            key = frozenset(("L", t.val) if t.is_logical_observable_id() else t.val
                            for t in instruction.targets_copy())
            p, old = instruction.args_copy()[0], found.get(key, 0.0)
            found[key] = p * (1 - old) + old * (1 - p)
    return {key: p for key, p in found.items() if key and p}


def check_join(rng: random.Random, q: int, n: int, feedback: bool, other: int | None = None) -> str:
    """
    Joins random texts, on n qudits or on n and `other` ones, compares with the text written out, and
    returns that text.
    """
    circuit, texts = join(rng, q, [random_piece(rng, q, k, feedback) for k in (n, other or n)])
    text = numbered(texts)
    assert mechanisms_of(circuit) == mechanisms_of(from_stim(text, q)), text
    if q == 2:
        observable_of = []
        for t in texts:
            used = [int(k) for k in re.findall(r"OBSERVABLE_INCLUDE\((\d+)\)", t)]
            observable_of += range(max(used, default=-1) + 1)
        ours, theirs = flips(circuit, observable_of), stim_flips("".join(texts))
        assert ours.keys() == theirs.keys(), text
        assert all(abs(p - theirs[key]) < 1e-9 for key, p in ours.items()), text
    return text


@pytest.mark.parametrize("feedback", [False, True])
@pytest.mark.parametrize("q", [2, 3, 5, 7])
def test_random_joined_circuits_are_the_text_written_out(q, feedback):
    rng = random.Random(1000 * q + feedback)
    for _ in range(12):
        check_join(rng, q, rng.randint(2, 4), feedback)


ROUND = "X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\nR 0\n"


@pytest.mark.parametrize("q", [2, 3])
def test_each_copy_reads_its_own_records(q):
    one = from_stim(ROUND, q)
    expected = mechanisms_of(from_stim(ROUND * 3, q))
    assert len(expected[2]) == 3
    repeated, added, grown = one * 3, one + one + one, one.copy()
    grown *= 3
    summed = one.copy()
    summed += one
    summed += one
    operations = one.copy()
    operations.operations = one.operations * 3
    listed = Circuit.from_operation_list(one.operations * 3, 1, q)
    for circuit in (repeated, 3 * one, added, grown, summed, operations, listed):
        assert mechanisms_of(circuit) == expected


def test_the_circuits_of_a_program_read_their_own_records():
    program = Program(from_stim(ROUND))
    program.append_circuit(from_stim(ROUND))
    np.random.seed(5)
    random.seed(5)
    joined = program.sample_detectors(2000)[0]
    np.random.seed(5)
    random.seed(5)
    written = Program(from_stim(ROUND * 2)).sample_detectors(2000)[0]
    assert np.array_equal(joined, written) and (joined[:, 0] != joined[:, 1]).any()


def test_feedback_and_decisions_read_their_own_records():
    text = "M 0\nCX rec[-1] 1\nX_ERROR(0.1) 0\nM 1\nDETECTOR rec[-1]\nR 1\n"
    assert mechanisms_of(from_stim(text) * 2) == mechanisms_of(from_stim(text * 2))
    first, second = "H 0\nM 0\nDECISION(0) rec[-1]\n", "H 0\nM 0\nDECISION(1) rec[-1]\nDECISION(2) rec[-2]\n"
    joined = from_stim("M 0\n" + first) + from_stim("M 0\n" + second)
    written, info = from_stim("M 0\n" + first + "M 0\n" + second, return_info=True)
    assert info.decisions == {0: 1, 1: 3, 2: 2}
    assert to_stim(joined) == to_stim(written)
    samples = [magic.compile_decision_sampler(c, seed=3).sample(200) for c in (joined, written)]
    assert all(np.array_equal(a, b) for a, b in zip(*samples))


def test_segments_of_a_branched_circuit_read_their_own_records():
    branched = magic.BranchedCircuit(1, 2, 1)
    branched.add(from_stim(ROUND))
    branched.add_if(0, from_stim(ROUND))
    branched.add(from_stim(ROUND))
    assert mechanisms_of(branched.resolve([1])) == mechanisms_of(from_stim(ROUND * 3))
    assert mechanisms_of(branched.resolve([0])) == mechanisms_of(from_stim(ROUND * 2))


def test_a_written_file_can_be_joined(tmp_path):
    path = write_circuit(from_stim(ROUND), "round.chp", directory=str(tmp_path))
    assert mechanisms_of(read_circuit(path) * 3) == mechanisms_of(from_stim(ROUND * 3))


def test_absolute_records_keep_their_meaning():
    """rec[k] with k >= 0 is record k of the whole circuit, also after a join."""
    circuit = Circuit(1, 3)
    circuit.add_gate("N1", 0, noise_channel="f", prob=0.1)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[0]")
    circuit.add_gate("RESET", 0)
    assert [op.params["expr"] for op in (circuit * 2).operations if op.name == "DETECTOR"] == ["rec[0]"] * 2
    assert [rows for _, rows in mechanisms_of(circuit * 2)[2]] == [[[(0, 1), (1, 1)]]]


@pytest.mark.parametrize("q", [2, 3, 2147483629])
@pytest.mark.parametrize("zero, plain", [("rec[-0]", "rec[0]"), ("rec[-0] + rec[-1]", "rec[0] + rec[-1]"),
                                         ("2*rec[-0]", "2*rec[0]"), ("rec[ - 00 ]", "rec[0]")])
def test_a_lookback_of_zero_is_record_0_in_every_copy(q, zero, plain):
    def joined(text):
        one = Circuit(2, q)
        for qudit, prob in ((0, 0.3), (1, 0.2)):
            one.add_gate("N1", qudit, noise_channel="f", prob=prob)
        one.add_gate("M", [0, 1])
        one.add_gate("DETECTOR", expr=text)
        one.add_gate("LOGICAL_OBSERVABLE", expr=text)
        one.add_gate("RESET", [0, 1])
        return one * 2 + one

    a, b = joined(zero), joined(plain)
    assert mechanisms_of(a) == mechanisms_of(b)
    for shots in (1, 300):
        rows = []
        for circuit in (a, b):
            random.seed(6)
            np.random.seed(6)
            rows.append(Program(circuit).sample_detectors(shots)[:2])
        assert all(np.array_equal(x, y) for x, y in zip(*rows))


def test_each_copy_adds_its_own_observables():
    """A LOGICAL_OBSERVABLE is a new observable, so the copies' observables sum to Stim's one."""
    text = "X_ERROR(0.1) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]\nR 0\n"
    twice = from_stim(text) * 2
    assert mechanisms_of(twice)[1] == 2 and mechanisms_of(from_stim(text * 2))[1] == 1
    assert flips(twice, [0, 0]) == pytest.approx(stim_flips(text * 2))


# The ancilla of a circuit from text, the qudit after the last one of that text.


def instructions(circuit: Circuit) -> list:
    return [(op.gate_name, op.qudit_index, op.target_index, op.params) for op in circuit.operations]


def last_record(circuit: Circuit) -> list:
    return np.asarray(Program(circuit).sample_measurements(3))[:, -1].tolist()


def test_the_ancilla_is_not_a_data_qubit_of_the_other_circuit():
    """The MPP of the left circuit went through qubit 1, so the M read its record, 1."""
    joined = from_stim("X 0\nMPP Z0") + from_stim("M 1")
    assert last_record(joined) == [0, 0, 0]
    assert instructions(joined) == instructions(from_stim("X 0\nMPP Z0\nM 1"))
    # The other way round, the ancilla erased a data qubit.
    assert last_record(from_stim("X 2") + from_stim("MPP Z0*Z1") + from_stim("M 2")) == [1, 1, 1]


@pytest.mark.parametrize("feedback", [False, True])
@pytest.mark.parametrize("q", [2, 3, 5, 7])
def test_random_circuits_of_different_widths(q, feedback):
    rng = random.Random(1000 * q + feedback + 500)
    for _ in range(12):
        check_join(rng, q, rng.randint(2, 5), feedback, rng.randint(2, 5))


WIDE = "I 0 1 2\nX 2\nM 2\n"
NARROW = "M(0.1) 0\nDETECTOR rec[-1]\n"
WIDE_NOISY = "X 2\nM(0.2) 1\nDETECTOR rec[-1]\nM 2\n"


@pytest.mark.parametrize("texts", [(NARROW, WIDE), (WIDE, NARROW), (NARROW, WIDE_NOISY), (WIDE_NOISY, NARROW),
                                   (NARROW, NARROW), (NARROW, WIDE, WIDE_NOISY), (WIDE, NARROW, NARROW),
                                   (WIDE_NOISY, NARROW, WIDE)])
@pytest.mark.parametrize("q", [2, 5])
def test_the_ancilla_goes_where_the_text_puts_it(q, texts):
    written = from_stim("".join(texts), q)
    circuits = [from_stim(t, q) for t in texts]
    before = [instructions(c) for c in circuits]
    added = circuits[0]
    for c in circuits[1:]:
        added = added + c
    grown = circuits[0].copy()
    for c in circuits[1:]:
        grown += c
    nested = circuits[0] + (circuits[1] + circuits[2]) if len(texts) == 3 else added
    for joined in (added, grown, nested):
        assert instructions(joined) == instructions(written) and joined.num_qudits == written.num_qudits
        assert (joined._ancilla, joined._ancilla_uses[0]) == (written._ancilla, written._ancilla_uses[0])
        assert instructions(joined * 2) == instructions(from_stim("".join(texts) * 2, q))
    program = Program(circuits[0])
    for c in circuits[1:]:
        program.append_circuit(c)
    assert [x for c in program.circuits for x in instructions(c)] == instructions(written)
    assert program.initial_tableau.num_qudits == written.num_qudits
    program.sample_detectors(4)
    if all(c.num_qudits == circuits[0].num_qudits for c in circuits):
        branched = magic.BranchedCircuit(circuits[0].num_qudits, q, 0)
        for c in circuits:
            branched.add(c)
        assert instructions(branched.resolve([])) == instructions(written)
    assert [instructions(c) for c in circuits] == before        # the circuits themselves have not changed


def test_the_segments_of_a_branched_circuit_do_not_share_the_ancilla_with_data():
    branched = magic.BranchedCircuit(2, 2, 1)
    branched.add(from_stim("X 1"))
    branched.add_if(0, from_stim("M(0.0) 0\nMPP Z0"))
    branched.add(from_stim("M 1"))
    for value in (0, 1):
        resolved = branched.resolve([value])
        assert last_record(resolved) == [1, 1, 1] and resolved.num_qudits == 3


def test_copies_and_noise_keep_the_ancilla():
    circuit = from_stim("X 0\nDEPOLARIZE1(0.01) 0\nM(0.01) 0\nTICK\nR 0\nX 0\nMPP Z0\n")
    data = from_stim("M 1")
    for made in (circuit, circuit.copy(), copy.copy(circuit), copy.deepcopy(circuit), circuit * 2,
                 pickle.loads(pickle.dumps(circuit)), circuit.without_noise(), magic.scale_noise(circuit, 0.001)):
        assert made._ancilla == 1 and last_record(made.without_noise() + data) == [0, 0, 0]
        assert (made + data)._ancilla == 2


def test_other_circuits_carry_no_mark():
    plain = from_stim("H 0\nCX 0 1\nM 0 1")
    built = Circuit(2, 3)
    built.add_gate("M", [0, 1])
    for circuit in (plain, plain + plain, plain * 2, built, built + built, plain.without_noise()):
        assert set(vars(circuit)) == {"num_qudits", "dimension", "operations", "gate_data"}
    assert not from_stim(NARROW).__eq__(plain)
    empty = from_stim(NARROW) * 0
    assert not hasattr(empty, "_ancilla")


def test_a_gate_of_the_user_on_the_ancilla_makes_it_data():
    for change in (lambda c: c.add_gate("X", 1), lambda c: c.add_gate("X", -1), lambda c: c.add_gate("CNOT", 0, 1),
                   lambda c: c.add_gate("TPP", "X0*Z1"), lambda c: c.operations.pop()):
        circuit = from_stim("X 0\nMPP Z0")
        change(circuit)
        kept = instructions(circuit)
        joined = circuit + from_stim("H 0")
        assert instructions(joined)[:len(kept)] == kept and joined.num_qudits == 2 and not hasattr(joined, "_ancilla")
    # The user's qubit keeps its value, and the ancilla of the other circuit makes room for it.
    circuit = from_stim("MPP Z0")
    circuit.add_gate("RESET", 1)
    circuit.add_gate("X", 1)
    assert last_record(circuit + from_stim("M 1")) == [1, 1, 1]
    joined = circuit + from_stim("MPP Z0") + from_stim("M 1")
    assert last_record(joined) == [1, 1, 1] and joined._ancilla == 2
    circuit += from_stim("MPP Z0")
    circuit += from_stim("M 1")
    assert last_record(circuit) == [1, 1, 1]


def test_a_circuit_built_by_hand_next_to_the_ancilla():
    circuit = from_stim("X 0\nMPP Z0")
    extra = Circuit(circuit.num_qudits)
    extra.add_gate("M", 0)
    for _ in range(3):                      # its qudit 1 is idle, so nothing moves
        circuit += extra
    assert (circuit._ancilla, circuit.num_qudits) == (1, 2)
    extra.add_gate("M", 1)
    assert last_record(circuit + extra) == [0, 0, 0]
    start = Circuit(2)                      # both qudits are declared, and used later
    start += from_stim("X 0\nMPP Z0")
    start.add_gate("M", 1)
    assert start._ancilla == 2 and last_record(start) == [0, 0, 0]


def test_negative_indices_mean_the_same_qudits():
    circuit = Circuit(3)
    circuit.add_gate("X", -1)
    circuit.add_gate("CNOT", -1, -2)
    joined = circuit + from_stim("MPP Z0*Z1") + from_stim("M 2 1")
    assert np.asarray(Program(joined).sample_measurements(2))[:, 1:].tolist()[0][-2:] == [1, 1]
    assert [x[1:3] for x in instructions(joined)[:2]] == [(2, None), (2, 1)]


def test_a_loop_of_additions_reads_the_sum_once(monkeypatch):
    from sdim import _ancilla
    read = []
    uses = _ancilla.uses
    monkeypatch.setattr(_ancilla, "uses", lambda ops, *a: read.append(len(ops)) or uses(ops, *a))
    piece = from_stim("M(0.1) 0 1")
    total = from_stim("M(0.1) 0 1")
    for _ in range(50):
        total += piece
    assert sum(read) < 60 * len(piece.operations) * 2
    assert instructions(total) == instructions(piece * 51)


def test_a_joined_circuit_that_was_written_out_reads_the_same(tmp_path):
    joined = from_stim("X 0\nMPP(0.25) Z0\nDETECTOR rec[-1]") + from_stim("M 1\nDETECTOR rec[-1]")
    expected = mechanisms_of(joined)
    path = write_circuit(joined, "joined.chp", directory=str(tmp_path))
    assert mechanisms_of(read_circuit(path)) == expected and mechanisms_of(from_stim(to_stim(joined))) == expected


def test_a_two_qudit_channel_on_the_ancilla_moves_with_it():
    """RESET, N2 with a data qudit and M on the ancilla, the form of a heralded error."""
    from sdim import _ancilla

    def herald(ancilla):
        circuit = Circuit(ancilla + 1)
        circuit.add_gate("RESET", ancilla)
        circuit.add_gate("N2", 0, ancilla, pauli_probs={"X,X": 0.25})
        circuit.add_gate("M", ancilla)
        circuit.add_gate("DETECTOR", expr="rec[-1]")
        _ancilla.mark(circuit, ancilla)
        return circuit

    after = from_stim("I 1\nM 0\nDETECTOR rec[-1]\nM 1\nDETECTOR rec[-1]")
    joined = herald(1) + after
    assert instructions(joined) == instructions(herald(2) + after) and joined._ancilla == 2
    detectors = Program(joined).sample_detectors(4000)[0] % 2
    assert (detectors[:, 0] == detectors[:, 1]).all() and not detectors[:, 2].any()
    assert 800 < detectors[:, 0].sum() < 1200


def test_to_stim_warns_of_detectors_without_coordinates():
    from sdim.stim_io import to_stim
    circuit, info = from_stim("M 0\nDETECTOR(1, 2) rec[-1]\n", return_info=True)
    _, plain = from_stim("M 0\nDETECTOR rec[-1]\n", return_info=True)
    with pytest.warns(UserWarning, match="has 2 detectors and info describes 1"):
        text = to_stim(circuit * 2, info)
    assert text.count("DETECTOR(1, 2) rec[-1]") == 1 and text.count("DETECTOR rec[-1]") == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        to_stim(circuit, info)
        to_stim(circuit * 2)
        to_stim(circuit * 2, plain)
