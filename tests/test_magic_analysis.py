"""
Tests of sdim.magic.analyze, the sparse analysis of Clifford+T circuits.

Three independent checks: the plain-Python sparse reference of tests/_magic_sparse.py (every
object, at small and at large q), the dense statevector oracle of tests/_statevector.py (the
determinism verdict and the noiseless value, at q = 3, 5, 7), and sdim.dem on circuits without
T gates.
"""
import time

import numpy as np
import pytest

import sdim
from sdim import magic
from sdim.dem import DetectorErrorModel

from . import _magic_circuits as circuits
from . import _magic_reference as ref
from . import _magic_sparse as sparse
from . import _statevector as sv

SMALL = (3, 5, 7)
LARGE = (65537, 1000003, 2147483629)


# ------------------------------------------------------------------------------ helpers
def as_sparse(an) -> sparse.SparseAnalysis:
    """The objects of a MagicAnalysis in the form of the reference code."""
    out = sparse.SparseAnalysis(an.dimension, an.num_targets)
    out.axis_pos = an.axis_instruction.tolist()
    out.axis_sign = an.axis_sign.tolist()
    out.img = [an.img(g) for g in range(an.num_axes)]
    out.kappa = [an.kappa(g) for g in range(an.num_axes)]
    out.b = an.axis_phase.tolist()
    out.zeta = [an.zeta(j) for j in range(an.num_targets)]
    out.c_det = an.target_phase.tolist()
    return out


def event_key(an, k):
    """The key that the reference code gives the event of gauge column k."""
    kind, instruction, qudit = an.gauge_event(k)
    return ("start", qudit) if kind == "start" else (kind, instruction)


def rank(rows, d):
    return len(sparse.row_reduce(rows, d))


def test_triangular_binary_gauges_keep_column_order_with_bounded_workspace():
    import tracemalloc

    n = 4096
    ptr = 8 * np.arange(n + 1, dtype=np.int64)
    # Overlapping supports, with the leading targets in reverse order and far from zero.
    first = (1 << 40) + np.arange(n, dtype=np.int64)[::-1]
    tgt = (first[:, None] + np.arange(8)).ravel()
    val = np.ones_like(tgt)
    magic._column_basis(ptr[:3], tgt[:16], val[:16], 2)
    tracemalloc.start()
    try:
        kept = magic._column_basis(ptr, tgt, val, 2)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    np.testing.assert_array_equal(kept, np.arange(n))
    assert peak < 1 << 20  # A Python echelon basis for these columns takes several MiB.


def check_against_reference(circ):
    """
    Every object of analyze against tests/_magic_sparse.py on one test circuit. The raw objects
    must be equal. The compressed gauge columns must be a subset of the raw ones with the rank of
    the whole gauge matrix, and the determinism verdict and the values must agree.
    """
    d = circ.d
    circuit = ref.to_sdim(circ)
    try:
        expect = sparse.analyze(d, circ.n, circ.ops, circ.detectors, compress=False)
    except AssertionError:
        # The reference asserts that a detector reading an M or M_X record has no component on
        # that qudit that fails to commute with the measured Pauli. Such detectors are covered
        # by the statevector tests only.
        return "skipped"
    if expect.clashes:
        # The reference tests the gates as written. sdim.magic would merge first (section 17).
        with pytest.raises(magic.MagicCircuitError) as error:
            magic._analyze(circuit, True, merge=None)
        g, h = expect.clashes[0]
        assert error.value.code == "NONCOMMUTING_T_GATES"
        assert error.value.gates == (expect.axis_pos[g], expect.axis_pos[h])
        return "noncommuting"
    raw = magic._analyze(circuit, False, check=False)
    assert raw.axis_instruction.tolist() == expect.axis_pos
    assert raw.axis_sign.tolist() == expect.axis_sign
    assert raw.axis_qudit.tolist() == [circ.ops[i][1] for i in expect.axis_pos]
    assert [raw.img(g) for g in range(raw.num_axes)] == expect.img
    assert [{event_key(raw, k): v for k, v in raw.kappa(g).items()} for g in range(raw.num_axes)] == expect.kappa
    assert [{event_key(raw, k): v for k, v in raw.zeta(j).items()} for j in range(raw.num_targets)] == expect.zeta
    assert raw.axis_phase.tolist() == expect.b
    assert raw.target_phase.tolist() == expect.c_det
    assert raw.num_gauge_columns == raw.num_gauge_events

    small = magic._analyze(circuit, True, check=False)
    assert small.num_gauge_events == raw.num_gauge_events
    raw_keys = [event_key(raw, k) for k in range(raw.num_gauge_columns)]
    keys = [event_key(small, k) for k in range(small.num_gauge_columns)]
    assert set(keys) <= set(raw_keys) and len(set(keys)) == len(keys)
    # The kept columns are the raw columns restricted, and they have the rank of all of them.
    for g in range(raw.num_axes):
        assert {keys[k]: v for k, v in small.kappa(g).items()} == {
            k: v for k, v in expect.kappa[g].items() if k in set(keys)}
    for j in range(raw.num_targets):
        assert {keys[k]: v for k, v in small.zeta(j).items()} == {
            k: v for k, v in expect.zeta[j].items() if k in set(keys)}
    rows = expect.kappa + expect.zeta
    columns = {}
    for r, row in enumerate(rows):
        for k, v in row.items():
            columns.setdefault(k, {})[r] = v
    assert small.num_gauge_columns == rank(list(columns.values()), d)
    assert rank([columns[k] for k in keys], d) == len(keys)
    for attr in ("img_ptr", "img_target", "img_value", "axis_phase", "target_phase"):
        assert np.array_equal(getattr(small, attr), getattr(raw, attr))

    verdicts = [sparse.determinism(expect, j) for j in range(expect.n_det)]
    for an in (raw, small):
        mine = [sparse.determinism(as_sparse(an), j) for j in range(expect.n_det)]
        assert mine == verdicts
    bad = [raw.target_name(j) for j, (ok, _) in enumerate(verdicts) if not ok]
    for compress in (True, False):
        if bad:
            with pytest.raises(magic.MagicCircuitError) as error:
                magic.analyze(circuit, compress=compress)
            assert error.value.code == "NONDETERMINISTIC_DETECTOR" and list(error.value.targets) == bad
        else:
            an = magic.analyze(circuit, compress=compress)
            assert an.reference.tolist() == [value for _, value in verdicts]
    return "random" if bad else "accepted"


def fixed_circuits(d):
    return (circuits.accepted_circuits(d) + [circuits.reset_reuse(d), circuits.worked_example(d),
                                             circuits.magic_protocol(d, commuting=False),
                                             circuits.x_repetition(d, 6), circuits.x_repetition(d, 2)]
            + [circuits.compute_uncompute(d, seed) for seed in range(4)]
            + [circuits.measure_reuse(d, seed) for seed in range(4)])


GATES_1 = ("H", "H_INV", "P", "P_INV", "X", "X_INV", "Z", "Z_INV", "T", "T_INV", "T", "M", "M_X", "RESET", "MUL")
GATES_2 = ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")


def random_ops(rng, d, n, length, magic_gates=True):
    ops = []
    for _ in range(length):
        if n > 1 and rng.random() < 0.3:
            a, b = (int(v) for v in rng.choice(n, size=2, replace=False))
            ops.append((str(rng.choice(GATES_2)), a, b))
            continue
        name = str(rng.choice(GATES_1))
        if name in ("T", "T_INV") and not magic_gates:
            name = "P"
        q = int(rng.integers(n))
        ops.append(("MUL", q, int(rng.integers(1, d))) if name == "MUL" else (name, q))
    return ops


def random_detectors(rng, d, ops, count):
    n_rec = sum(op[0] in ("M", "M_X") for op in ops)
    dets = []
    for _ in range(count if n_rec else 0):
        size = int(rng.integers(1, min(n_rec, 3) + 1))
        recs = rng.choice(n_rec, size=size, replace=False)
        dets.append({int(r): int(rng.integers(1, d)) for r in recs})
    return dets


def random_circuit(d, seed, magic_gates=True):
    """A random circuit with gates of every kind, mid-circuit measurements and resets."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 4))
    ops = random_ops(rng, d, n, int(rng.integers(4, 14)), magic_gates)
    ops += [(str(rng.choice(["M", "M_X"])), q) for q in range(n)]
    return ref.Circuit(d, n, ops, random_detectors(rng, d, ops, 3), name=f"random(d={d}, seed={seed})")


def mutated_circuit(d, seed):
    """An accepted circuit with a few random gates inserted, so that many verdicts are close calls."""
    rng = np.random.default_rng(seed)
    base = [circuits.compute_uncompute(d, seed, n=2, n_clifford=4, n_diag=5), circuits.measure_reuse(d, seed),
            circuits.worked_example(d), circuits.phase_axis(d), circuits.hidden(d)][seed % 5]
    ops = list(base.ops)
    for _ in range(int(rng.integers(0, 3))):
        extra = random_ops(rng, d, base.n, 1)[0]
        if extra[0] in ("M", "M_X"):
            continue
        ops.insert(int(rng.integers(len(ops) + 1)), extra)
    return ref.Circuit(d, base.n, ops, base.detectors, name=f"mutated(d={d}, seed={seed})")


# ------------------------------------------------------------------------------ the sparse reference
@pytest.mark.parametrize("d", SMALL + LARGE)
def test_objects_match_the_sparse_reference_on_fixed_circuits(d):
    seen = {check_against_reference(circ) for circ in fixed_circuits(d)}
    assert seen == {"accepted", "random", "noncommuting"}


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_objects_match_the_sparse_reference_on_random_circuits(d):
    seen = {"accepted": 0, "random": 0, "noncommuting": 0, "skipped": 0}
    for seed in range(120):
        seen[check_against_reference(random_circuit(d, seed))] += 1
        seen[check_against_reference(mutated_circuit(d, seed))] += 1
    assert min(seen[k] for k in ("accepted", "random", "noncommuting")) >= 10, seen


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_laws_from_the_compressed_model_match_the_reference(d):
    """The law of random totals (F, T) from the compressed objects equals the law from the raw reference."""
    rng = np.random.default_rng(d)
    for circ in circuits.accepted_circuits(d) + [circuits.reset_reuse(d), circuits.measure_reuse(d, 1)]:
        expect = sparse.analyze(d, circ.n, circ.ops, circ.detectors, compress=False)
        mine = as_sparse(magic.analyze(ref.to_sdim(circ)))
        for _ in range(20):
            F = {j: int(rng.integers(1, d)) for j in range(expect.n_det) if rng.random() < 0.5}
            T = {g: int(rng.integers(1, d)) for g in range(expect.N) if rng.random() < 0.4}
            assert sparse.law_from_totals(mine, F, T) == sparse.law_from_totals(expect, F, T)


# ------------------------------------------------------------------------------ the statevector oracle
def oracle_verdicts(circ):
    """(deterministic, value) of every detector from the exact noiseless law."""
    law = ref.oracle_law(circ)
    out = []
    for j in range(law.ndim):
        marginal = law.sum(axis=tuple(k for k in range(law.ndim) if k != j))
        out.append((bool(marginal.max() > 1 - 1e-9), int(marginal.argmax())))
    return out


def check_against_statevector(circ):
    circuit = ref.to_sdim(circ)
    try:
        an = magic.analyze(circuit)
    except magic.MagicCircuitError as error:
        if error.code == "NONCOMMUTING_T_GATES":
            return "noncommuting"
        assert error.code == "NONDETERMINISTIC_DETECTOR"
        expect = [f"D{j}" for j, (ok, _) in enumerate(oracle_verdicts(circ)) if not ok]
        assert list(error.targets) == expect, circ.name
        return "random"
    verdicts = oracle_verdicts(circ)
    assert all(ok for ok, _ in verdicts), circ.name
    assert an.reference.tolist() == [value for _, value in verdicts], circ.name
    return "accepted"


@pytest.mark.parametrize("d", SMALL)
def test_verdict_and_value_match_the_statevector(d):
    seen = {"accepted": 0, "random": 0, "noncommuting": 0}
    cases = [c for c in fixed_circuits(d) if "x_repetition" not in c.name]
    count = {3: 150, 5: 80, 7: 40}[d]
    cases += [random_circuit(d, seed) for seed in range(count)] + [mutated_circuit(d, seed) for seed in range(count)]
    for circ in cases:
        if not circ.detectors:
            continue
        seen[check_against_statevector(circ)] += 1
    assert seen["accepted"] >= 20 and seen["random"] >= 20, seen


@pytest.mark.parametrize("d", SMALL)
def test_nonzero_reference_value_is_recorded(d):
    """A deterministic detector with a non-zero value is accepted, and its value is the oracle's."""
    lam = 2 if d == 3 else 1
    # T^-1 X T on |+> is X times a diagonal Clifford. Undoing the Clifford leaves X|+> = |+>,
    # and a Z gate then moves the X^-1 eigenvalue.
    ops = [("H", 0), ("T", 0), ("X", 0), ("T_INV", 0), ("X_INV", 0)] + [("P", 0)] * lam + [("Z", 0)] * lam
    ops += [("X", 0), ("Z", 0), ("Z", 0), ("M_X", 0)]
    circ = ref.Circuit(d, 1, ops, [{0: 1}], name="nonzero")
    an = magic.analyze(ref.to_sdim(circ))
    verdicts = oracle_verdicts(circ)
    assert verdicts[0][0] and an.reference.tolist() == [verdicts[0][1]] and an.reference[0] != 0
    assert an.num_axes == 2 and an.axis_phase.tolist() != [0, 0]


# ------------------------------------------------------------------------------ closed forms at any q
@pytest.mark.parametrize("d", SMALL + LARGE)
def test_worked_example_closed_form(d):
    """The objects of the worked example of the theory note, which have the same form at every q."""
    an = magic.analyze(ref.to_sdim(circuits.worked_example(d)), compress=False)
    assert an.lam == (2 if d == 3 else 1)
    assert an.axis_sign.tolist() == [1, -1, 1, -1] and an.axis_qudit.tolist() == [0, 0, 0, 0]
    assert an.axis_instruction.tolist() == [2, 3, 5, 7]
    assert [an.img(g) for g in range(4)] == [{0: d - 1, 1: 1}] * 2 + [{1: 1}] * 2
    assert [an.gauge_event(k) for k in range(2)] == [("start", -1, 0), ("start", -1, 1)]
    assert [an.kappa(g) for g in range(4)] == [{0: d - 1}] * 2 + [{0: d - 1, 1: d - 1}] * 2
    assert an.axis_phase.tolist() == [0] * 4 and an.target_phase.tolist() == [0, 0]
    assert an.reference.tolist() == [0, 0]
    assert [an.zeta(j) for j in range(2)] == [{}, {}]


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_phase_axis_values_closed_form(d):
    """
    The circuit acts on sum_k |kk> as X_0, so Z_0 Z_1^-1 reads 1 and X_0 X_1 reads 0 at every q.
    Its axes carry phases, so the value needs the b terms and, at q = 3, the sum mod 9.
    """
    an = magic.analyze(ref.to_sdim(circuits.phase_axis(d)))
    assert an.reference.tolist() == [1, 0]
    assert any(an.axis_phase.tolist())


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_cubic_value_closed_form(d):
    """
    T on |+>, then the detector X^-1 pushed through T^-1 by hand: T X^-1 T^-1 is, by (3.1) of the
    note with a = -1, a scalar times X^-1 Z^(lam / 2) S_Z(-lam). The circuit applies T, then the
    inverse Clifford Z^(-lam / 2) ... so that the state is |+> again up to the scalar. Here we
    only use that T; T; T_INV; T_INV and T; T_INV pairs read 0, and that 2 inv(2) = 1.
    """
    for pattern in (["T", "T_INV"], ["T", "T", "T_INV", "T_INV"], ["T_INV", "T", "T", "T_INV"]):
        circuit = sdim.Circuit(1, d)
        circuit.add_gate("H", 0)
        for name in pattern:
            circuit.add_gate(name, 0)
        circuit.add_gate("M_X", 0)
        circuit.add_gate("DETECTOR", expr="rec[-1]")
        an = magic.analyze(circuit)
        assert an.reference.tolist() == [0]
        assert an.num_axes == len(pattern) and an.num_gauge_columns == 1
        assert [an.img(g) for g in range(an.num_axes)] == [{0: 1}] * len(pattern)
        assert [an.kappa(g) for g in range(an.num_axes)] == [{0: d - 1}] * len(pattern)


# ------------------------------------------------------------------------------ refusals
def test_dimension_refusals():
    # q = 2 is accepted (section 19 of the note); composite q is refused.
    for d in (4, 6, 9, 15):
        circuit = sdim.Circuit(1, d)
        circuit.add_gate("H", 0)
        circuit.add_gate("M", 0)
        with pytest.raises(magic.MagicCircuitError, match="^UNSUPPORTED_DIMENSION: ") as error:
            magic.analyze(circuit)
        assert error.value.code == "UNSUPPORTED_DIMENSION" and isinstance(error.value, ValueError)
        assert str(d) in str(error.value)
    with pytest.raises(TypeError):
        magic.analyze("H 0")


@pytest.mark.parametrize("d,tail", [(5, ["T", "T"]), (3, ["T", "T"]), (7, ["T"]), (2147483629, ["T_INV"])])
def test_noncommuting_gates_are_named(d, tail):
    """
    The first pair of gates whose axes do not commute is named. Trailing gates about one axis that
    multiply to a non-Clifford gate (T^2) are not merged away. Those that multiply to a Clifford
    are, see tests/test_magic_merge.py.
    """
    circuit = sdim.Circuit(2, d)
    circuit.add_gate("H", 1)
    circuit.add_gate("T", 1)
    circuit.add_gate("H", 1)
    for name in tail:
        circuit.add_gate(name, -1)
    circuit.add_gate("M", 1)
    with pytest.raises(magic.MagicCircuitError) as error:
        magic.analyze(circuit)
    message = str(error.value)
    assert message.startswith(f"NONCOMMUTING_T_GATES: T at instruction 1 (qudit 1) and {tail[0]} at instruction 3 "
                              "(qudit 1) have axes that do not commute.")
    assert error.value.gates == (1, 3) and error.value.code == "NONCOMMUTING_T_GATES"


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_random_targets_are_named(d):
    circuit = sdim.Circuit(2, d)
    circuit.add_gate("H", [0, 1])
    circuit.add_gate("T", 0)
    circuit.add_gate("M_X", [0, 1])
    circuit.add_gate("M", 1)
    circuit.add_gate("DETECTOR", expr="rec[0]")          # X after T on |+>: random
    circuit.add_gate("DETECTOR", expr="rec[1]")          # deterministic
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[2]")  # Z on |+>: random
    with pytest.raises(magic.MagicCircuitError) as error:
        magic.analyze(circuit)
    assert error.value.targets == ("D0", "L0") and error.value.code == "NONDETERMINISTIC_DETECTOR"
    assert str(error.value).startswith("NONDETERMINISTIC_DETECTOR: These detectors / observables are random "
                                       "without noise, so the circuit has no extended detector error model: D0, L0.")


def test_stabilizer_simulators_point_to_an_existing_module():
    circuit = sdim.Circuit(1, 3)
    circuit.add_gate("T", 0)
    with pytest.raises(ValueError, match="sdim.magic"):
        DetectorErrorModel.from_circuit(circuit)
    assert callable(sdim.magic.analyze)


# ------------------------------------------------------------------------------ circuits without T gates
@pytest.mark.parametrize("d", SMALL + LARGE)
def test_t_free_circuits_agree_with_sdim_dem(d):
    """Without T gates a circuit is accepted exactly when sdim.dem accepts it, with the same named targets."""
    seen = {True: 0, False: 0}
    for seed in range(150):
        circ = random_circuit(d, 1000 + seed, magic_gates=False)
        if not circ.detectors:
            continue
        circuit = ref.to_sdim(circ)
        try:
            DetectorErrorModel.from_circuit(circuit)
            dem_bad = None
        except ValueError as error:
            assert "not deterministic" in str(error)
            dem_bad = str(error).split(": ")[1].split(", ")
        try:
            an = magic.analyze(circuit)
            assert dem_bad is None, circ.name
            assert an.num_axes == 0 and an.num_gauge_columns == 0
            assert an.reference.tolist() == an.target_phase.tolist()
            if d in SMALL:
                assert [(True, v) for v in an.reference.tolist()] == oracle_verdicts(circ)
        except magic.MagicCircuitError as error:
            assert list(error.targets) == dem_bad, circ.name
        seen[dem_bad is None] += 1
    assert seen[True] >= 15 and seen[False] >= 15, seen


def test_noise_gate_on_one_qudit_twice_is_refused_as_in_sdim_dem():
    circuit = sdim.Circuit(2, 3)
    circuit.add_gate("H", 0)
    circuit.add_gate("N2", 0, -2, prob=0.1)
    circuit.add_gate("M_X", 0)
    circuit.add_gate("DETECTOR", expr="rec[0]")
    with pytest.raises(ValueError) as expect:
        DetectorErrorModel.from_circuit(circuit)
    with pytest.raises(ValueError) as error:
        magic.analyze(circuit)
    assert str(error.value) == str(expect.value) and "acts on qudit 0 twice" in str(error.value)


def test_noise_gates_are_ignored_and_the_random_state_is_kept():
    d = 5
    circ = circuits.mid_measure(d)
    clean = magic.analyze(ref.to_sdim(circ))
    noisy = sdim.Circuit(circ.n, d)
    kept = []
    for op in circ.ops:
        kept.append(len(noisy.operations))
        noisy.add_gate(op[0], *op[1:])
        noisy.add_gate("N1", op[1], noise_channel="d", prob=0.01)
        noisy.add_gate("I", op[1])
        if len(op) == 3:
            noisy.add_gate("N2", op[1], op[2], prob=0.01)
    for det in circ.detectors:
        noisy.add_gate("DETECTOR", expr=" + ".join(f"{c % d}*rec[{r}]" for r, c in det.items()))
    np.random.seed(11)
    state = np.random.get_state()[1].copy()
    an = magic.analyze(noisy)
    assert np.array_equal(np.random.get_state()[1], state)
    assert an.axis_instruction.tolist() == [kept[i] for i in clean.axis_instruction.tolist()]
    assert an.gauge_instruction.tolist() == [kept[i] if i >= 0 else -1 for i in clean.gauge_instruction.tolist()]
    for attr in ("axis_sign", "axis_phase", "img_ptr", "img_target", "img_value", "kappa_ptr", "kappa_column",
                 "kappa_value", "zeta_ptr", "zeta_column", "zeta_value", "target_phase", "reference", "gauge_kind",
                 "gauge_qudit"):
        assert np.array_equal(getattr(an, attr), getattr(clean, attr)), attr


def test_determinism_test_in_small_chunks(monkeypatch):
    """The (D1) sum gives the same verdicts when it is split into many chunks."""
    for d in (3, 2147483629):
        for circ in fixed_circuits(d)[:8] + [circuits.x_repetition(d, 6)]:
            full = check_against_reference(circ)
            monkeypatch.setattr(magic, "_PAIR_CHUNK", 3)
            assert check_against_reference(circ) == full
            monkeypatch.undo()


# ------------------------------------------------------------------------------ scaling
def memory_circuit(d, length, rounds):
    """
    An X-basis repetition memory with one layer of T gadgets in a middle round: on every data
    qudit T, X, T_INV, X_INV and the diagonal Clifford that makes the four gates act as the
    identity. A detector compares each ancilla record with the round before. Every detector stays
    deterministic.
    """
    lam = 2 if d == 3 else 1
    circuit = sdim.Circuit(2 * length - 1, d)
    data = list(range(length))
    anc = list(range(length, 2 * length - 1))
    circuit.add_gate("H", data)
    for r in range(rounds):
        circuit.add_gate("H", anc)
        for i, a in enumerate(anc):
            circuit.add_gate("CNOT", a, i)
            circuit.add_gate("CNOT_INV", a, i + 1)
        circuit.add_gate("M_X", anc)
        circuit.add_gate("RESET", anc)
        m = len(anc)
        for i in range(m):
            if r == 0:
                circuit.add_gate("DETECTOR", expr=f"rec[{i - m}]")
            else:
                circuit.add_gate("DETECTOR", expr=f"rec[{i - m}] - rec[{i - 2 * m}]")
        if r == rounds // 2 - 1:
            for q in data:
                circuit.add_gate("T", q)
                circuit.add_gate("X", q)
                circuit.add_gate("T_INV", q)
                circuit.add_gate("X_INV", q)
                for _ in range(lam):
                    circuit.add_gate("P", q)
                for _ in range(lam):
                    circuit.add_gate("Z", q)
                circuit.add_gate("X", q)
                circuit.add_gate("X_INV", q)
    circuit.add_gate("M_X", data)
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return circuit


@pytest.mark.parametrize("d", SMALL)
def test_memory_circuit_matches_the_statevector(d):
    circuit = memory_circuit(d, 2, 2)
    law = sv.detector_law(circuit, with_noise=False, reference="zero")
    an = magic.analyze(circuit)
    assert law[tuple(an.reference.tolist())] > 1 - 1e-9
    assert an.num_axes == 4


@pytest.mark.parametrize("d", LARGE)
def test_large_d_memory_circuit_runs_in_seconds(d):
    """No cost in q: the analysis of a distance 15 memory at a large prime takes what it takes at q = 3."""
    magic.analyze(memory_circuit(3, 3, 2))          # compile the kernel
    times = {}
    for dim in (3, d):
        circuit = memory_circuit(dim, 15, 15)
        start = time.perf_counter()
        an = magic.analyze(circuit)
        times[dim] = time.perf_counter() - start
        assert an.num_axes == 30 and an.reference.tolist() == [0] * an.num_targets
        # The compressed gauge rows do not grow with the number of rounds.
        assert np.diff(an.kappa_ptr).max() <= 2
        assert an.num_gauge_columns <= 2 * 15 and an.num_gauge_events > 5 * 15
    assert times[d] < 5.0 and times[d] < 5 * times[3] + 0.5


# ------------------------------------------------------------------------------ fault rows from the sweep
def unit_fault_rows(an, circuit):
    """
    The rows (f, tau) of every unit fault, read from probes of the prepared sweep: one X and one
    Z probe after every instruction (and before the first) on every qudit. A probe row lists
    detectors, observables and then axes, so it splits at the number of targets.
    """
    sweep = an._sweep
    n, n_real = an.num_qudits, an.num_targets
    sites = [(after, q) for after in range(-1, len(circuit.operations)) for q in range(n)]
    # The op of the sweep that an instruction became. No test circuit holds an identity gate.
    assert sweep.instruction.tolist() == list(range(len(circuit.operations)))
    probe_op = np.repeat([after for after, _ in sites], 2)
    probe_qudit = np.repeat([q for _, q in sites], 2)
    probe_kind = np.tile([0, 1], len(sites))
    ptr, tgt, val, _, _ = sweep.run(probe_op, probe_qudit, probe_kind)
    rows = {}
    for i, site in enumerate(sites):
        pair = []
        for k in (2 * i, 2 * i + 1):
            row = dict(zip(tgt[ptr[k]:ptr[k + 1]].tolist(), val[ptr[k]:ptr[k + 1]].tolist()))
            pair.append(({j: v for j, v in row.items() if j < n_real},
                         {j - n_real: v for j, v in row.items() if j >= n_real}))
        rows[site] = pair
    return rows


def law_points(an, model, rows, faults):
    """The support of the law (6.1), (6.2) of a fault set, as absolute outcomes."""
    d, n = an.dimension, an.num_targets
    F, T = {}, {}
    for after, q, x, z in faults:
        (fx, tx), (fz, tz) = rows[(after, q)]
        assert all(an.axis_instruction[g] > after for g in list(tx) + list(tz))
        for target, source, scale in ((F, fx, x), (F, fz, z), (T, tx, x), (T, tz, z)):
            sparse.dict_add(target, source, scale, d)
    offset, basis = sparse.law_from_totals(model, F, T)
    base = [(int(an.reference[j]) + offset.get(j, 0)) % d for j in range(n)]
    span = ref.span_points([[row.get(j, 0) for j in range(n)] for row in basis], d, n)
    return {tuple(int((a + b) % d) for a, b in zip(base, c)) for c in span}


@pytest.mark.parametrize("d", SMALL)
def test_fault_rows_from_the_sweep_give_the_statevector_law(d):
    """
    The private probe hook gives the fault rows f and tau. With the compressed analysis they give
    the exact law of single faults and of random fault sets, also for faults right before and
    right after a T gate.
    """
    rng = np.random.default_rng(40 + d)
    n_sets = {3: 40, 5: 20, 7: 8}[d]
    cases = circuits.accepted_circuits(d) + [circuits.reset_reuse(d), circuits.worked_example(d),
                                             circuits.measure_reuse(d, 1), circuits.compute_uncompute(d, 2)]
    coins = 0
    for circ in cases:
        circuit = ref.to_sdim(circ)
        an = magic.analyze(circuit)
        model = as_sparse(an)
        rows = unit_fault_rows(an, circuit)
        n_ops = len(circ.ops)

        def random_fault(after=None):
            if after is None:
                after = int(rng.integers(-1, n_ops))
            x, z = 0, 0
            while x == 0 and z == 0:
                x, z = int(rng.integers(d)), int(rng.integers(d))
            return (after, int(rng.integers(circ.n)), x, z)

        fault_sets = []
        for g in rng.choice(an.num_axes, size=min(an.num_axes, 4), replace=False):
            at = int(an.axis_instruction[g])
            q = int(an.axis_qudit[g])
            fault_sets += [[(at - 1, q, 1, 0)], [(at, q, 1, 0)], [(at - 1, q, int(rng.integers(1, d)), 1)],
                           [(at, q, int(rng.integers(1, d)), int(rng.integers(d)))]]
        fault_sets += [[random_fault()] for _ in range(n_sets)]
        fault_sets += [[random_fault() for _ in range(int(rng.integers(2, 5)))] for _ in range(n_sets)]
        for faults in fault_sets:
            forced = [sv.Fault(*fault) for fault in sorted(faults, key=lambda f: f[0])]
            law = sv.detector_law(circuit, forced, with_noise=False, reference="zero")
            support, flat = ref.law_support(law)
            assert flat, (circ.name, faults)
            assert support == law_points(an, model, rows, faults), (circ.name, faults)
            coins += len(support) > 1
    assert coins >= 20
