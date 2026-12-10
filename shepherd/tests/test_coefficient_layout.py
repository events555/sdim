"""
The coefficient_layout option of the ler experiment.

"repeat" must stay the circuit the experiment always built. "multiply" is checked against the
tableau: with the data shifted to a random vector r first, every ancilla round must read H_Z r
deterministically and the final data must read r, so the MUL gates act in the right direction
and undo each other. With the data in a superposition, each round must agree with the final data,
so the layout leaves the data unchanged as an operator and not only on basis states.
"""

from __future__ import annotations

import random
import re
import time
import tracemalloc

import numpy as np
import pytest
from sdim import Circuit, Program
from sdim.dem import DetectorErrorModel

from shepherd.benchmarking.ler import MAX_REPEAT_GATES, LogicalErrorRate
from shepherd.codes.css import CSSCode, hgp, lacross_checks, repetition_code, surface_code
from shepherd.noise_model import Channel, GateNoise, NoiseModel
from shepherd.studies import STUDIES
from test_bulk_build import _assert_same, _reference_build

ORACLE_QS = (5, 7, 65537, 1000003, 2147483629)
LARGE = (65537, 1000003, 2147483629)


def _random_code(q: int, seed: int) -> CSSCode:
    """A hypergraph product of two dense random matrices, so most coefficients are not 1 or -1."""
    rng = np.random.default_rng(seed)
    h1 = rng.integers(1, q, size=(2, 3))
    h2 = rng.integers(1, q, size=(2, 4))
    return hgp(h1, h2, q, distance=None, label="random")


def _classical_code(q: int, seed: int) -> CSSCode:
    """Z checks only, with random coefficients and some zeros."""
    rng = np.random.default_rng(seed)
    hz = rng.integers(0, q, size=(4, 7)) * (rng.random((4, 7)) < 0.7)
    hz[:, 0] = rng.integers(2, q - 1, size=4)          # no zero row, and coefficients far from 1
    return CSSCode(q, np.zeros((0, 7), dtype=np.int64), hz, distance=None, label="classical")


def _with_prefix(circuit: Circuit, prefix) -> Circuit:
    """`circuit` after the gates `prefix(out)` adds."""
    out = Circuit(circuit.num_qudits, circuit.dimension)
    prefix(out)
    for op in circuit.operations:
        qudits = [op.qudit_index] if op.target_index is None else [op.qudit_index, op.target_index]
        out.add_gate(op.name, *qudits, **op.params)
    return out


def _records(circuit: Circuit):
    """One tableau shot: the (qudit, value, deterministic) of every M, in circuit order."""
    results = Program(circuit).simulate(shots=1)        # grouped by qudit, in time order
    by_qudit: dict[int, list] = {}
    for r in results:
        by_qudit.setdefault(r.qudit_index, []).append(r)
    position = dict.fromkeys(by_qudit, 0)
    out = []
    for op in circuit.operations:
        if op.name in ("M", "RESET"):
            r = by_qudit[op.qudit_index][position[op.qudit_index]]
            position[op.qudit_index] += 1
            if op.name == "M":
                out.append((r.qudit_index, r.measurement_value, r.deterministic))
    assert sum(position.values()) == len(results)
    return out


_TERM = re.compile(r"^(\d+)\*rec\[(-\d+)\]$")


def _annotations(circuit: Circuit, values: list[int]):
    """The DETECTOR and LOGICAL_OBSERVABLE values on the M outcomes `values`, in circuit order."""
    q = circuit.dimension
    out = {"DETECTOR": [], "LOGICAL_OBSERVABLE": []}
    seen = 0
    for op in circuit.operations:
        if op.name == "M":
            seen += 1
        elif op.name in out:
            total = 0
            for term in op.params["expr"].split(" + "):
                c, k = _TERM.match(term).groups()
                total += int(c) * values[seen + int(k)]
            out[op.name].append(total % q)
    return out["DETECTOR"], out["LOGICAL_OBSERVABLE"]


def _codes(q):
    return [_random_code(q, 1), _random_code(q, 2), _classical_code(q, 3)]


@pytest.mark.parametrize("q", ORACLE_QS)
@pytest.mark.parametrize("rounds", (0, 1, 3))
def test_multiply_reads_a_shifted_data_vector(q, rounds):
    rng = np.random.default_rng(q + rounds)
    for code in _codes(q):
        n, hz = code.n, code.H_Z
        m = hz.shape[0]
        built = LogicalErrorRate(q, rounds=rounds, coefficient_layout="multiply").build(code)
        r = rng.integers(0, q, size=n)

        def shift(out):
            for j in np.flatnonzero(r):
                out.add_gate("X", int(j))
                out.add_gate("MUL", int(j), a=int(r[j]))

        recs = _records(_with_prefix(built, shift))
        syndrome = [sum(int(hz[i, j]) * int(r[j]) for j in range(n)) % q for i in range(m)]
        assert len(recs) == rounds * m + n
        assert all(det for _, _, det in recs)
        for k in range(rounds):
            assert [v for _, v, _ in recs[k * m:(k + 1) * m]] == syndrome
        assert [v for _, v, _ in recs[rounds * m:]] == [int(x) for x in r]

        # The detectors and observables of the tableau shot.
        dets, obs = _annotations(built, [v for _, v, _ in recs])
        lz = code.logical_z_matrix()
        expected_obs = [sum(int(lz[i, j]) * int(r[j]) for j in range(n)) % q
                        for i in range(lz.shape[0])]
        expected_dets = syndrome + [0] * (m * rounds) if rounds else syndrome
        assert dets == expected_dets
        assert obs == expected_obs


@pytest.mark.parametrize("q", ORACLE_QS)
def test_multiply_leaves_a_superposed_data_state_unchanged(q):
    for seed, code in enumerate(_codes(q)):
        n, hz = code.n, code.H_Z
        m = hz.shape[0]
        rounds = 3
        built = LogicalErrorRate(q, rounds=rounds, coefficient_layout="multiply").build(code)
        rng = np.random.default_rng(seed)
        superposed = np.flatnonzero(rng.random(n) < 0.5)

        def fourier(out):
            for j in superposed:
                out.add_gate("H", int(j))

        circuit = _with_prefix(built, fourier)
        for shot_seed in range(3):
            random.seed(shot_seed)
            recs = _records(circuit)
            final = [v for _, v, _ in recs[rounds * m:]]
            syndrome = [sum(int(hz[i, j]) * final[j] for j in range(n)) % q for i in range(m)]
            for k in range(rounds):
                assert [v for _, v, _ in recs[k * m:(k + 1) * m]] == syndrome
            # The rounds after the first are fixed by the first.
            assert all(det for _, _, det in recs[m:rounds * m])


@pytest.mark.parametrize("q", (5, 7))
def test_multiply_dem_is_deterministic(q):
    mul_noise = NoiseModel(q, gates={"CNOT": GateNoise(Channel("dep", 0.01, True), "after"),
                                     "MUL": GateNoise(Channel("dep", 0.02), "after"),
                                     "M": GateNoise(Channel("flip", 0.01), "before")})
    for code in _codes(q):
        clean = LogicalErrorRate(q, rounds=2, coefficient_layout="multiply").build(code)
        assert sum(op.name == "MUL" for op in clean.operations) > 0
        for model in (NoiseModel.circuit_level(q, 0.003, two_qudit="N2"),
                      NoiseModel.circuit_level(q, 0.003), mul_noise):
            dem = DetectorErrorModel.from_circuit(model.apply(clean))
            assert len(dem.mechanisms) > 0
        # The MUL gates are single-qudit gates of the noise model.
        noisy = mul_noise.apply(clean)
        num_mul = sum(op.name == "MUL" for op in clean.operations)
        n1_after_mul = sum(a.name == "MUL" and b.name == "N1"
                           for a, b in zip(noisy.operations, noisy.operations[1:]))
        assert n1_after_mul == num_mul


def _builtin_codes(q):
    return [surface_code(3, q), surface_code(5, q), repetition_code(5, q),
            hgp(lacross_checks(6, 2), lacross_checks(5, 2), q, distance=3, label="lacross")]


@pytest.mark.parametrize("q", (2, 3, 5, 7) + LARGE)
def test_repeat_is_the_default_and_the_old_circuit(q):
    for code in _builtin_codes(q):
        for rounds in (0, 2, "d"):
            default = LogicalErrorRate(q, rounds=rounds).build(code)
            repeat = LogicalErrorRate(q, rounds=rounds, coefficient_layout="repeat").build(code)
            multiply = LogicalErrorRate(q, rounds=rounds, coefficient_layout="multiply").build(code)
            reference = _reference_build(LogicalErrorRate(q, rounds=rounds), code)
            _assert_same(default, reference)
            _assert_same(repeat, reference)
            _assert_same(multiply, reference)          # only 1 and -1 in the built-in families


def test_studies_build_the_same_circuits_with_either_layout():
    for study in STUDIES.values():
        for code in study.codes():
            if code.n > 150:
                continue
            params = dict(study.experiment_params)
            default = LogicalErrorRate(code.dimension, **params).build(code)
            multiply = LogicalErrorRate(code.dimension, **params,
                                        coefficient_layout="multiply").build(code)
            _assert_same(multiply, default)


@pytest.mark.parametrize("q", (5, 7))
def test_repeat_with_other_coefficients_is_the_old_circuit(q):
    for code in _codes(q):
        exp = LogicalErrorRate(q, rounds=2)
        _assert_same(exp.build(code), _reference_build(exp, code))


def test_metadata_names_the_layout_only_when_it_is_multiply():
    code = surface_code(3, 3)
    assert LogicalErrorRate(3, rounds=1).metadata(code) == {
        "experiment": "ler", "rounds": 1, "basis": "Z"}
    assert LogicalErrorRate(3, rounds=1, coefficient_layout="repeat").metadata(code) == {
        "experiment": "ler", "rounds": 1, "basis": "Z"}
    assert LogicalErrorRate(3, rounds=1, coefficient_layout="multiply").metadata(code) == {
        "experiment": "ler", "rounds": 1, "basis": "Z", "coefficient_layout": "multiply"}


def test_unknown_layout_is_refused():
    with pytest.raises(ValueError, match="coefficient_layout must be 'repeat' or 'multiply'"):
        LogicalErrorRate(3, coefficient_layout="spread")


def _one_coefficient_code(q: int, c: int) -> CSSCode:
    hz = np.array([[1, c, 0], [0, 1, 1]], dtype=np.int64)
    return CSSCode(q, np.zeros((0, 3), dtype=np.int64), hz, distance=None)


def test_repeat_refuses_above_the_limit():
    # q = 509: the largest |s| is 254, so every coefficient builds.
    code = _one_coefficient_code(509, 254)
    built = LogicalErrorRate(509, rounds=1).build(code)
    assert sum(op.name == "CNOT" for op in built.operations) == 254 + 3
    # q = 521: |s| = 260 for c = 260 or c = 261 (s = -260).
    for c in (260, 261):
        with pytest.raises(ValueError, match='coefficient_layout="multiply"') as info:
            LogicalErrorRate(521, rounds=1).build(_one_coefficient_code(521, c))
        assert f"limit of {MAX_REPEAT_GATES}" in str(info.value)
        assert "260 SUM or SUM_INV gates" in str(info.value)
        LogicalErrorRate(521, rounds=1, coefficient_layout="multiply").build(
            _one_coefficient_code(521, c))
    # Without rounds there are no SUM gates, so nothing is refused.
    LogicalErrorRate(521, rounds=0).build(_one_coefficient_code(521, 260))


def test_repeat_refuses_before_allocating():
    q = 2147483629
    code = _one_coefficient_code(q, q // 2)
    tracemalloc.start()
    start = time.perf_counter()
    with pytest.raises(ValueError, match='coefficient_layout="multiply"'):
        LogicalErrorRate(q, rounds=3).build(code)
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert elapsed < 1
    assert peak < 10**7


def _counts(circuit):
    names = [op.name for op in circuit.operations]
    return {g: names.count(g) for g in ("CNOT", "CNOT_INV", "MUL")}, len(names)


def test_multiply_gate_count_does_not_depend_on_q():
    pattern = np.array([[1, 1, 0, 1], [0, 1, 1, 1]])
    counts = set()
    for q in (7, 11, 257, 65537, 1000003, 2147483629):
        rng = np.random.default_rng(q)
        h1 = pattern * rng.integers(2, q - 1, size=pattern.shape)
        code = hgp(h1, h1, q, distance=None)
        built = LogicalErrorRate(q, rounds=3, coefficient_layout="multiply").build(code)
        hz = code.H_Z_sparse
        special = int(np.sum((hz.vals != 1) & (hz.vals != q - 1)))
        count, total = _counts(built)
        assert count["MUL"] == 3 * 2 * special
        assert count["CNOT"] + count["CNOT_INV"] == 3 * hz.nnz
        counts.add((total, count["CNOT"] + count["CNOT_INV"], count["MUL"]))
    assert len(counts) == 1


@pytest.mark.parametrize("q", LARGE)
def test_multiply_at_large_q_and_size_in_seconds(q):
    """A product of two random sparse 40 x 50 matrices: 4100 qudits, 2000 Z checks, 10 rounds."""
    rng = np.random.default_rng(7)
    h1 = rng.integers(2, q - 1, size=(40, 50)) * (rng.random((40, 50)) < 0.08)
    h2 = rng.integers(2, q - 1, size=(40, 50)) * (rng.random((40, 50)) < 0.08)
    start = time.perf_counter()
    code = hgp(h1, h2, q, distance=None)
    built = LogicalErrorRate(q, rounds=10, coefficient_layout="multiply").build(code)
    elapsed = time.perf_counter() - start
    nnz = code.H_Z_sparse.nnz
    assert len(built.operations) > 10 * nnz
    assert elapsed < 30


def _builtin_noisy_models(q):
    return [NoiseModel.circuit_level(q, 0.003), NoiseModel.circuit_level(q, 0.003, two_qudit="N2"),
            NoiseModel.standard(q, p_1q=0.002, p_2q=0.004, p_meas=0.003, p_reset=0.003,
                                p_idle=0.001, two_qudit_gates=("CNOT", "CNOT_INV"))]


def _n1_after_mul(noisy) -> tuple[int, int]:
    """(number of MUL gates, number of MUL gates followed at once by exactly one N1 on that qudit)."""
    ops = noisy.operations
    num_mul = sum(op.name == "MUL" for op in ops)
    hits = 0
    for i, op in enumerate(ops):
        if op.name != "MUL":
            continue
        nxt = ops[i + 1] if i + 1 < len(ops) else None
        after = ops[i + 2] if i + 2 < len(ops) else None
        if (nxt is not None and nxt.name == "N1" and nxt.qudit_index == op.qudit_index
                and (after is None or not (after.name == "N1"
                                           and after.qudit_index == op.qudit_index))):
            hits += 1
    return num_mul, hits


def test_mul_rule_order():
    q = 5
    cl = NoiseModel.circuit_level(q, 0.003)
    assert cl.mul_rule() is cl.gate("I")
    st = _builtin_noisy_models(q)[2]
    assert st.mul_rule() is st.gate("H")
    only_z = NoiseModel(q, gates={"Z": GateNoise(Channel("phase", 0.01), "after"),
                                  "P": GateNoise(Channel("flip", 0.02), "after")})
    assert only_z.mul_rule() is only_z.gate("P")
    own = NoiseModel(q, gates={"MUL": GateNoise(Channel("flip", 0.04), "after"),
                               "H": GateNoise(Channel("dep", 0.01), "after")})
    assert own.mul_rule() is own.gate("MUL") and own.with_mul_noise() is own
    for perfect in (NoiseModel.code_capacity(q, 0.01), NoiseModel.phenomenological(q, 0.01)):
        assert perfect.mul_rule() is None and perfect.with_mul_noise() is perfect


def test_noise_model_changes_only_under_multiply():
    q = 5
    for model in _builtin_noisy_models(q) + [NoiseModel.phenomenological(q, 0.01)]:
        before = model.fingerprint()
        repeat = LogicalErrorRate(q, rounds=1).noise_model(model)
        assert repeat is model and model.fingerprint() == before and model.gate("MUL") is None
        mult = LogicalErrorRate(q, rounds=1, coefficient_layout="multiply").noise_model(model)
        assert model.fingerprint() == before and "MUL" not in model.gates
        if model.mul_rule() is not None:
            assert mult.fingerprint() != before and mult.gate("MUL") is model.mul_rule()


@pytest.mark.parametrize("q", (5, 7))
def test_builtin_models_put_single_qudit_noise_after_mul(q):
    for code in _codes(q):
        exp = LogicalErrorRate(q, rounds=2, coefficient_layout="multiply")
        clean = exp.build(code)
        for model in _builtin_noisy_models(q):
            charged = exp.noise_model(model)
            channel = charged.gate("MUL").channel
            assert channel.kind == "dep" and not channel.two_qudit
            noisy = charged.apply(clean)
            num_mul, hits = _n1_after_mul(noisy)
            assert num_mul > 0 and hits == num_mul
            for i, op in enumerate(noisy.operations[:-1]):
                if op.name == "MUL":
                    n1 = noisy.operations[i + 1]
                    assert n1.params["noise_channel"] == "d" and n1.params["prob"] == channel.p
            dem = DetectorErrorModel.from_circuit(noisy)
            assert len(dem.mechanisms) > 0


@pytest.mark.parametrize("q", (5, 7))
def test_multiply_study_charges_mul(q):
    from shepherd.study import Study
    for noise in (lambda q, p: NoiseModel.circuit_level(q, p),
                  lambda q, p: NoiseModel.circuit_level(q, p, two_qudit="N2"),
                  lambda q, p: NoiseModel.standard(q, p_1q=p, p_2q=p, p_meas=p, p_reset=p,
                                                   p_idle=p, two_qudit_gates=("CNOT", "CNOT_INV"))):
        ids = {}
        for layout in ("repeat", "multiply"):
            study = Study(name="m", description="", experiment="ler",
                          experiment_params={"rounds": 2, "coefficient_layout": layout},
                          codes=lambda: [_random_code(q, 1)], noise=noise, ps=[0.01])
            (pt,) = study.points()
            ids[layout] = (pt.task.strong_id(), pt.task.json_metadata["noise_fingerprint"])
            if layout == "multiply":
                num_mul, hits = _n1_after_mul(pt.task.circuit)
                assert num_mul > 0 and hits == num_mul
                assert all(b.params["prob"] == 0.01 and b.params["noise_channel"] == "d"
                           for a, b in zip(pt.task.circuit.operations, pt.task.circuit.operations[1:])
                           if a.name == "MUL")
        assert ids["repeat"][0] != ids["multiply"][0]
        assert ids["repeat"][1] != ids["multiply"][1]
        assert ids["repeat"][1] == noise(q, 0.01).fingerprint()[:16]


@pytest.mark.parametrize("q", LARGE)
def test_builtin_mul_noise_is_flat_in_q(q):
    """The same code shape at every large q: the noisy circuit has the same size, and builds fast."""
    pattern = np.array([[1, 1, 0, 1], [0, 1, 1, 1]])
    h1 = pattern * np.random.default_rng(3).integers(2, q - 1, size=pattern.shape)
    code = hgp(h1, h1, q, distance=None)
    exp = LogicalErrorRate(q, rounds=3, coefficient_layout="multiply")
    start = time.perf_counter()
    clean = exp.build(code)
    sizes = []
    for model in _builtin_noisy_models(q):
        noisy = exp.noise_model(model).apply(clean)
        num_mul, hits = _n1_after_mul(noisy)
        assert num_mul > 0 and hits == num_mul
        sizes.append(len(noisy.operations))
    elapsed = time.perf_counter() - start
    exp7 = LogicalErrorRate(7, rounds=3, coefficient_layout="multiply")
    small = exp7.build(hgp(pattern * 3, pattern * 3, 7, distance=None))
    assert sizes == [len(exp7.noise_model(m).apply(small).operations)
                     for m in _builtin_noisy_models(7)]
    assert elapsed < 5
