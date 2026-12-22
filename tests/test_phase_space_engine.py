"""
The phase space engine (sdim/_phase_space.py and native/src/phase_space.cpp): its records against the
exact law of tests/_phase_space.py, and the two implementations against each other, byte for byte.
"""

import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _phase_space as engine
from sdim.program import _IR_DTYPE
from sdim.tableau.tableau_prime import ExtendedTableau
from tests import _phase_space as reference, _statevector
from tests.test_phase_space import random_circuit

BIG = (65537, 2147483629)
COMPOSITE = (9, 15, 21, 25, 27, 2147483645)     # the last one is 5 * 19 * 22605091


def ir_of(circuit):
    """The IR and noise model that compile_ir takes, with FEEDBACK, which Program._build_ir refuses."""
    rows, slots = [], []
    noise = Circuit(circuit.num_qudits, circuit.dimension)
    records = 0
    for op in circuit.operations:
        a, b, params = op.qudit_index, op.target_index, op.params or {}
        scalar = 0
        if op.name in ("M", "M_X", "RESET"):
            if op.name != "RESET":
                slots.append(records)
            records += 1
        elif op.name in ("N1", "N2"):
            noise.add_gate(op.name, a, b, **params)
        elif op.name == "MUL":
            scalar = params.get("a", params.get("scalar"))
        elif op.name == "FEEDBACK":
            x, z = reference.FEEDBACK[params["pauli"]]
            b, scalar = slots[params["rec"]], x + 3 * z
        rows.append((op.gate_id, a, -1 if b is None else b, scalar))
    model = Program._build_ir([noise], 1, sample_noise=False)[3]
    return np.array(rows, dtype=_IR_DTYPE), model


def compiled(circuit, start=None):
    ir, model = ir_of(circuit)
    return engine.compile_ir(ir, circuit.num_qudits, circuit.dimension, model, start)


def noise_circuit(rng, q, n, gates):
    """A random circuit with every kind and mode of noise, for q too large for exact laws too."""
    c = random_circuit(rng, q, n, gates, gates // 4, noise=2, feedback=True)
    out = Circuit(n, q)
    makers = [
        lambda a, b: out.add_gate("N1", a, noise_channel=rng.choice("dfp"), prob=rng.choice((0.05, 1.0, 0.0))),
        lambda a, b: out.add_gate("N2", a, b, prob=rng.choice((0.02, 1.0))),
        lambda a, b: out.add_gate("N1", a, pauli_probs={"X": 0.1, "Z2": 0.05, "XZ": 0.2}),
        lambda a, b: out.add_gate("N2", a, b, pauli_probs={"X,Z2": 0.5, "I,X": 0.5}),
        lambda a, b: out.add_gate("N2", a, b, pauli_probs={"X*,Z*": 0.05, "I,X*Z*": 0.1}),
        lambda a, b: out.add_gate("N1", a, pauli_probs={"X*": 0.05, "Z*": 0.1, "X*Z*": 0.02}),
    ]
    if q <= 5:
        weights = np.random.default_rng(rng.randrange(2 ** 32)).random(q ** 4)
        makers.append(lambda a, b: out.add_gate("N2", a, b, prob_dist=weights / weights.sum()))
    for op in c.operations:
        if op.name == "FEEDBACK":
            gate = {"X": "CNOT", "X_INV": "CNOT_INV", "Z": "CZ", "Z_INV": "CZ_INV"}[op.params["pauli"]]
            seen = sum(o.name in ("M", "M_X") for o in out.operations)
            out.add_gate(gate, f"rec[{op.params['rec'] - seen if op.params['rec'] >= 0 else op.params['rec']}]",
                         op.qudit_index)
        elif op.name not in ("N1", "N2"):
            out.add_gate(op.name, op.qudit_index, op.target_index, **(op.params or {}))
        if rng.random() < 0.4:
            rng.choice(makers)(*rng.sample(range(n), 2))
    return out


def random_start(rng, q, n):
    """The points of the state of a random tableau, as compile_ir takes them."""
    s = np.array([[rng.randrange(q) for _ in range(2 * n)] for _ in range(n)], dtype=np.int64)
    return s, np.array([rng.randrange(q) for _ in range(2 * n)], dtype=np.int64)


def chi_squared(counts: dict, law: dict, shots: int) -> tuple:
    """The statistic and degrees of freedom, with the outcomes expected fewer than 5 times as one."""
    assert set(counts) <= set(law), "a record of probability zero"
    statistic, bins, rare_expected, rare_found = 0.0, 0, 0.0, 0
    for record, p in law.items():
        expected, found = p * shots, counts.get(record, 0)
        if expected < 5:
            rare_expected += expected
            rare_found += found
        else:
            statistic += (found - expected) ** 2 / expected
            bins += 1
    if rare_expected >= 5:
        statistic += (rare_found - rare_expected) ** 2 / rare_expected
        bins += 1
    return statistic, max(bins - 1, 0)


def counts_of(records) -> dict:
    values, counts = np.unique(records, axis=0, return_counts=True)
    return dict(zip(map(tuple, values.tolist()), counts.tolist()))


def assert_law(circuits, shots, seed):
    """Each circuit's records against its exact law: no impossible record, and one chi squared over all."""
    rng = random.Random(seed)
    statistic, freedom = 0.0, 0
    for c in circuits:
        records, _ = compiled(c).run(rng.getrandbits(64), shots)
        s, f = chi_squared(counts_of(records), reference.record_law(c, noise_terms), shots)
        statistic += s
        freedom += f
    # Chi squared has mean f and variance 2 f.  Five sigma on both sides.
    assert abs(statistic - freedom) < 5 * np.sqrt(2 * freedom) + 1, (statistic, freedom)


def noise_terms(op, q):
    """_statevector._noise_terms, with pauli_probs."""
    table = (op.params or {}).get("pauli_probs")
    if table is None:
        return _statevector._noise_terms(op, q)
    terms = [(1.0 - sum(table.values()), [])]
    for key, p in table.items():
        paulis = [()]
        for e in key:
            choices = range(1, q) if e == "*" else (e,)
            paulis = [k + (v,) for k in paulis for v in choices]
        terms += [(p / len(paulis), [(i // 2, k[i], k[i + 1]) for i in range(0, len(k), 2)]) for k in paulis]
    return [t for t in terms if t[0] > 0]


@pytest.mark.parametrize("part", range(4))
def test_law_of_1000_circuits(part):
    """250 random circuits each: every gate, resets, feedback and noise, at q = 3, 5 and 7."""
    rng = random.Random(1000 + part)
    circuits = []
    for k in range(250):
        q = (3, 3, 3, 5, 7)[k % 5]
        n = 3 if q == 3 and k % 2 else 2
        noise = 0 if q == 7 else (1 if q == 5 or n == 3 else 2) * (k % 3 > 0)
        circuits.append(random_circuit(rng, q, n, 16, 2 if q > 3 else 3, noise=noise, feedback=k % 4 < 2))
    assert_law(circuits, 3000, part)


@pytest.mark.parametrize("q,count", ((9, 40), (15, 12)))
def test_law_at_composite_dimensions(q, count):
    """Every gate, resets and noise, against exact laws. sdim has no FEEDBACK there."""
    rng = random.Random(q)
    circuits = [random_circuit(rng, q, 2, 16, 1 + (q == 9 and k % 4 > 0), noise=int(q == 9 and k % 4 == 0))
                for k in range(count)]
    assert_law(circuits, 20000, q)


@pytest.mark.parametrize("q", (3, 5))
def test_law_of_every_noise_kind(q):
    rng = random.Random(q)
    circuits = []
    while len(circuits) < (24 if q == 3 else 8):
        c = noise_circuit(rng, q, 2, 6)
        if sum(op.name in ("N1", "N2") for op in c.operations) <= 4:
            circuits.append(c)
    assert_law(circuits, 20000, q)


@pytest.mark.parametrize("q", (3, 5, 7, *BIG, 15, COMPOSITE[-1]))
def test_noise_rate(q):
    """Hits per shot and exponents of a gate, whose shots share one sequence of trials with other gates."""
    c = Circuit(2, q)
    for _ in range(20):
        c.add_gate("N1", 0, noise_channel="f", prob=0.01)
        c.add_gate("M", 0)
        c.add_gate("N1", 1, noise_channel="f", prob=0.3)
        c.add_gate("M", 1)
    shots = 20000
    records, _ = compiled(c).run(5, shots)
    for column, p in ((0, 0.01), (1, 0.3)):
        steps = np.diff(records[:, column::2], axis=1, prepend=0) % q
        hits = np.count_nonzero(steps, axis=0)
        assert (np.abs(hits - p * shots) < 5 * np.sqrt(p * shots)).all()
        total = steps[steps != 0].mean()
        assert abs(total - q / 2) < 5 * q / np.sqrt(12 * hits.sum())


@pytest.mark.parametrize("q", (3, 5, *BIG, *COMPOSITE))
def test_records_with_fixed_relations(q):
    """Repeated measurements, and the ZZ and XX values of an entangled pair, at every size of q."""
    c = Circuit(4, q)
    c.add_gate("H", 0)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("MUL", 1, a=2)
    c.add_gate("X", 1)
    for a in (0, 0, 1):
        c.add_gate("M", a)
    c.add_gate("H", 2)
    c.add_gate("CNOT", 2, 3)
    c.add_gate("M_X", [2, 3])
    r, _ = compiled(c).run(11, 5000)
    r = r.astype(object)
    assert ((r >= 0) & (r < q)).all()
    assert (r[:, 0] == r[:, 1]).all() and ((2 * r[:, 0] + 1 - r[:, 2]) % q == 0).all()
    assert ((r[:, 3] + r[:, 4]) % q == 0).all()
    assert len(set(r[:, 0])) >= min(q, 4500)


@pytest.mark.parametrize("q", (3, 5, 7, *BIG))
def test_start_from_a_tableau(q):
    """The tableau that a random circuit leaves, as the start of a second one."""
    rng = random.Random(q)
    n = 3
    statistic, freedom = 0.0, 0
    for _ in range(8):
        program = Program(random_circuit(rng, q, n, 25, 3))
        program.simulate(shots=1)
        tableau = program.stabilizer_tableau
        start = engine.tableau_points(tableau)
        rows, constants = start
        for _ in range(3):
            point = constants
            for row in rows:
                point = (point + rng.randrange(q) * row) % q
            phases = engine.tableau_phases(tableau.x_block, tableau.z_block, point, q)
            assert np.array_equal(phases, tableau.phase_vector)

        second = Circuit(n, q)
        for name, a, b in (("CNOT", 0, 1), ("P", 1, None), ("H", 2, None), ("CZ", 1, 2), ("M", 1, None)):
            second.add_gate(name, a, b)
        for a in range(n):
            second.add_gate(rng.choice(("M", "M_X")), a)
        shots = 3000 if q < 10 else 200
        ours, _ = compiled(second, start).run(rng.getrandbits(64), shots)
        theirs = Program(second, tableau=tableau).sample_measurements(shots, method="tableau")
        # The same columns are fixed, and at small q the same records come with the same frequency.
        for column in range(ours.shape[1]):
            fixed = len(set(theirs[:, column])) == 1
            assert fixed == (len(set(ours[:, column])) == 1)
            assert not fixed or ours[0, column] == theirs[0, column]
        if q < 10:
            found, expected = counts_of(ours), counts_of(theirs)
            for record in set(found) | set(expected):
                x, y = found.get(record, 0), expected.get(record, 0)
                statistic += (x - y) ** 2 / (x + y)
            freedom += len(set(found) | set(expected)) - 1
    assert abs(statistic - freedom) < 5 * np.sqrt(2 * freedom) + 1


def same_plan(a, b):
    for name in ("steps", "gates", "records", "coord", "class_of", "class_log", "class_start", "members"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype and np.array_equal(x, y), name
    assert a.rows == b.rows


@pytest.mark.skipif(not _backend.native_available(), reason="needs the C++ extension")
@pytest.mark.parametrize("q", (3, 5, 7, *BIG, 9, 15, COMPOSITE[-1]))
def test_native_and_numba_give_the_same_bytes(q, monkeypatch):
    rng = random.Random(q + 1)
    for k in range(12):
        n = rng.choice((2, 5, 9))
        c = noise_circuit(rng, q, n, 60)
        start = random_start(rng, q, n) if k % 3 == 0 else None
        plan = compiled(c, start)
        with _backend._without_native():
            same_plan(plan, compiled(c, start))
        for shots in (1, 2, rng.randrange(3, 64), 64, rng.randrange(65, 512), 512, 1024 + rng.randrange(1, 64), 1300):
            seed = rng.getrandbits(64)
            with _backend._without_native():
                expected, point = plan.run(seed, shots)
            for isa in _backend.native_supported_isas():
                monkeypatch.setattr(_backend, "native_isa", lambda isa=isa: isa)
                records, last = plan.run(seed, shots)
                assert np.array_equal(records, expected) and np.array_equal(last, point), (isa, shots)
                monkeypatch.undo()
            smallest = np.min_scalar_type(q - 1)
            for dtype in {smallest, np.dtype(np.uint32), np.dtype(np.int32), np.dtype(np.uint64)}:
                out = np.empty(expected.shape, dtype=dtype)
                plan.run(seed, shots, out=out)
                assert np.array_equal(out, expected), dtype


@pytest.mark.parametrize("q", (3, 5))
def test_ranges_of_shots(q):
    """Ranges give the rows of the whole run, into any row stride, and the point only at the end."""
    plan = compiled(noise_circuit(random.Random(q), q, 4, 40))
    block, shots = plan.block, 3 * plan.block + 17
    whole, point = plan.run(9, shots)
    assert not np.array_equal(whole, plan.run(10, shots)[0])
    first, none = plan.run(9, shots, 0, 2 * block)
    assert none is None and np.array_equal(first, whole[:2 * block])
    wide = np.full((2 * (shots - 2 * block), whole.shape[1] + 3), 9, dtype=np.int32)
    _, last = plan.run(9, shots, 2 * block, shots, wide[::2, 1:-2])
    assert np.array_equal(wide[::2, 1:-2], whole[2 * block:]) and np.array_equal(last, point)
    assert (wide[1::2] == 9).all() and (wide[:, 0] == 9).all() and (wide[:, -2:] == 9).all()
    assert plan.run(9, shots, shots, shots)[0].shape == (0, whole.shape[1])
    for bad in ((1, shots), (0, block + 1), (block, 0), (0, shots + 1)):
        with pytest.raises(ValueError, match="Cannot run shots"):
            plan.run(9, shots, *bad)
    with pytest.raises(ValueError, match="need shape"):
        plan.run(9, shots, out=np.empty((shots, 1), dtype=np.int64))


def test_a_copy_waits_for_noise_on_its_row():
    """Two coordinates on one row, with noise before and after the CNOT that makes them so."""
    c = Circuit(3, 3)
    c.add_gate("H", 0)
    c.add_gate("N1", 0, noise_channel="f", prob=1.0)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("N1", 0, noise_channel="f", prob=0.5)
    c.add_gate("N1", 1, noise_channel="f", prob=0.5)
    c.add_gate("CNOT", 1, 2)
    c.add_gate("N1", 2, noise_channel="f", prob=0.5)
    c.add_gate("M", [0, 1, 2])
    assert_law([c], 20000, 1)


def test_refusals():
    def ir(*rows):
        return np.array(list(rows), dtype=_IR_DTYPE)

    for q in (2, 4, 1, 2 ** 31 + 11):
        with pytest.raises(ValueError, match="odd dimension"):
            engine.compile_ir(ir((14, 0, -1, 0)), 1, q)
    with pytest.raises(ValueError, match="gate id 23"):
        engine.compile_ir(ir((23, 0, -1, 0)), 1, 5)
    with pytest.raises(ValueError):
        engine.compile_ir(ir((22, 0, -1, 5)), 1, 5)
    with pytest.raises(IndexError, match="qudit index 1"):
        engine.compile_ir(ir((5, 1, -1, 0)), 1, 5)
    with pytest.raises(IndexError, match="target index -3"):
        engine.compile_ir(ir((9, 1, -3, 0)), 2, 5)
    with pytest.raises(ValueError, match="twice"):
        engine.compile_ir(ir((9, 1, -1, 0)), 2, 5)
    with pytest.raises(ValueError, match="noise model"):
        engine.compile_ir(ir((17, 0, -1, 0)), 1, 5)
    with pytest.raises(ValueError, match="earlier record"):
        engine.compile_ir(ir((33, 0, 0, 1), (14, 0, -1, 0)), 1, 5)
    with pytest.raises(ValueError, match="pair"):
        tableau = ExtendedTableau(1, 3)
        tableau.destab_x_block[:] = 2
        engine.tableau_points(tableau)


def test_empty_plans():
    for rows in ([], [(5, 0, -1, 0)]):
        plan = engine.compile_ir(np.array(rows, dtype=_IR_DTYPE), 2, 3)
        for shots in (0, 1, 600):
            records, point = plan.run(1, shots)
            assert records.shape == (shots, 0) and (point is None) == (shots == 0)
    records, point = engine.compile_ir(np.array([(14, 0, -1, 0)], dtype=_IR_DTYPE), 1, 3).run(1, 1000)
    assert (records == 0).all() and point[0] == 0


def test_plain_python_kernels():
    """NUMBA_DISABLE_JIT=1 without the extension: the same records and no overflow warnings."""
    # The checkout goes last on the path, as in the wheel tests, so that an installed sdim is the one tested.
    root = str(Path(__file__).resolve().parents[1])
    code = f"""
import random, sys, warnings
import numpy as np
sys.path.append({root!r})
warnings.simplefilter("error")
from tests.test_phase_space_engine import compiled, noise_circuit
for q in (3, 5, 2147483629):
    plan = compiled(noise_circuit(random.Random(3), q, 3, 12))
    for shots in (3, 70):
        print(plan.run(2 ** 64 - 1, shots)[0].tolist())
"""
    outputs = []
    for off in ("0", "1"):
        env = dict(os.environ, NUMBA_DISABLE_JIT=off, SDIM_NO_NATIVE="1")
        done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        outputs.append(done.stdout)
    assert outputs[0] == outputs[1] and len(outputs[0]) > 100
