"""
Circuits read from Stim text and then repeated or joined: every way to join them gives the detectors,
observables and controlled Paulis of the text written out, as in Stim.
"""
import pickle
import random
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


def check_join(rng: random.Random, q: int, n: int, feedback: bool) -> str:
    """Joins random texts, compares with the text written out, and returns that text."""
    circuit, texts = join(rng, q, [random_piece(rng, q, n, feedback) for _ in range(2)])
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
