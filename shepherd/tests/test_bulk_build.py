"""
LogicalErrorRate.build and NoiseModel.apply against the per-gate code they replaced.

`_reference_build` and `_reference_apply` are the old bodies of the two methods, which added
every instruction with `Circuit.add_gate`. The circuits must be equal operation for operation.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from sdim import Circuit

from shepherd.benchmarking.ler import LogicalErrorRate, _expr, _signed
from shepherd.codes.css import CSSCode, hgp, lacross_checks, repetition_code, surface_code
from shepherd.noise_model import (_MEASUREMENTS, _N1_CODE, Channel, GateNoise, IdleNoise,
                                  NoiseModel, NoiseModelError)

SMALL = (2, 3, 5)
LARGE = (65537, 1000003, 2147483629)


def _reference_build(exp: LogicalErrorRate, code: CSSCode) -> Circuit:
    q, n, hz = code.dimension, code.n, code.H_Z
    _, lz = code.logical_matrices()
    m = hz.shape[0]
    rounds = exp.rounds_for(code)
    data = list(range(n))
    anc = list(range(n, n + m))
    c = Circuit(n + (m if rounds else 0), q)
    num_meas = 0
    prev = None
    for _ in range(rounds):
        c.add_gate("I", data)
        c.add_gate("TICK")
        for i in range(m):
            for j in np.nonzero(hz[i])[0]:
                s = _signed(int(hz[i, j]), q)
                for _ in range(abs(s)):
                    c.add_gate("CNOT" if s > 0 else "CNOT_INV", int(j), anc[i])
        c.add_gate("TICK")
        c.add_gate("M", anc)
        cur = list(range(num_meas, num_meas + m))
        num_meas += m
        c.add_gate("RESET", anc)
        for i in range(m):
            terms = [(1, cur[i])] if prev is None else [(1, cur[i]), (q - 1, prev[i])]
            c.add_gate("DETECTOR", expr=_expr(terms, q, num_meas))
        c.add_gate("TICK")
        prev = cur
    if rounds == 0:
        c.add_gate("I", data)
        c.add_gate("TICK")
    c.add_gate("M", data)
    first = num_meas
    num_meas += n
    for i in range(m):
        terms = [(int(hz[i, j]), first + int(j)) for j in np.nonzero(hz[i])[0]]
        if prev is not None:
            terms.append((q - 1, prev[i]))
        c.add_gate("DETECTOR", expr=_expr(terms, q, num_meas))
    for row in lz:
        terms = [(int(row[j]), first + int(j)) for j in np.nonzero(row)[0]]
        c.add_gate("LOGICAL_OBSERVABLE", expr=_expr(terms, q, num_meas))
    return c


def _reference_emit(out, gate_name, noise, qudits):
    ch = noise.channel
    if ch.p == 0:
        return
    if len(qudits) == 1:
        out.add_gate("N1", qudits[0], noise_channel=_N1_CODE[ch.kind], prob=ch.p)
        return
    if ch.two_qudit:
        if ch.kind != "dep":
            raise NoiseModelError(f"gates.{gate_name}: a two-qudit channel becomes sdim's N2, which is "
                                  f"two-qudit depolarizing; {ch.kind!r} is not available")
        out.add_gate("N2", qudits[0], qudits[1], prob=ch.p)
        return
    picked = {"control": qudits[:1], "target": qudits[1:], "both": qudits}[noise.target]
    for qd in picked:
        out.add_gate("N1", qd, noise_channel=_N1_CODE[ch.kind], prob=ch.p)


def _reference_apply(model: NoiseModel, circuit: Circuit) -> Circuit:
    if circuit.dimension != model.dimension:
        raise NoiseModelError("dimension")
    n = circuit.num_qudits
    out = Circuit(n, circuit.dimension)
    use_idle = bool(model.idle.contexts) and any(op.name == "TICK" for op in circuit.operations)
    touched: set[int] = set()
    measures = False

    def end_layer():
        nonlocal measures
        if use_idle:
            ch = model.idle_channel("measurement" if measures else "default")
            idle = [i for i in range(n) if i not in touched]
            if ch is not None and ch.p > 0 and idle:
                out.add_gate("N1", idle, noise_channel=_N1_CODE[ch.kind], prob=ch.p)
        touched.clear()
        measures = False

    for op in circuit.operations:
        name, params = op.name, dict(op.params)
        if name == "TICK":
            end_layer()
            out.add_gate("TICK")
            continue
        if name in ("DETECTOR", "LOGICAL_OBSERVABLE"):
            out.add_gate(name, **params)
            continue
        qudits = [op.qudit_index] if op.target_index is None else [op.qudit_index, op.target_index]
        if name in ("N1", "N2"):
            out.add_gate(name, *qudits, **params)
            continue
        touched.update(qudits)
        measures = measures or name in _MEASUREMENTS
        noise = model.gate(name)
        if noise is not None and noise.when == "before":
            _reference_emit(out, name, noise, qudits)
        out.add_gate(name, *qudits, **params)
        if noise is not None and noise.when == "after":
            _reference_emit(out, name, noise, qudits)
    end_layer()
    return out


def _param(value):
    return value.tolist() if isinstance(value, np.ndarray) else value


def _ops(circuit):
    """Every field of every instruction, with the parameters in their order and with their types."""
    return [(op.gate_name, op.name, op.gate_id, op.qudit_index, type(op.qudit_index),
             op.target_index, type(op.target_index),
             [(k, type(v), _param(v)) for k, v in op.params.items()]) for op in circuit.operations]


def _assert_same(got: Circuit, expected: Circuit):
    assert (got.num_qudits, got.dimension) == (expected.num_qudits, expected.dimension)
    assert len(got.operations) == len(expected.operations)
    assert _ops(got) == _ops(expected)
    assert all(op.gate_data is got.gate_data for op in got.operations)


def _codes(q):
    codes = [surface_code(2, q), surface_code(3, q), surface_code(5, q), repetition_code(4, q),
             hgp(lacross_checks(6, 2), lacross_checks(5, 2), q, distance=3, label="lacross"),
             hgp(lacross_checks(5, 2, True), lacross_checks(5, 2, True), q, distance=2,
                 label="lacross_periodic")]
    if q <= 5:
        # Coefficients other than 1 and -1: |s| SUM gates each, so only at small q.
        codes.append(hgp(np.array([[1, 2, 0], [0, 1, 3]]), np.array([[2, 1, 0, 0], [0, 1, 1, 4]]),
                         q, distance=2, label="coefficients"))
    return codes


def _models(q):
    standard = dict(p_1q=0.001, p_2q=0.002, p_meas=0.003, p_reset=0.004, p_idle=0.005,
                    p_idle_measurement=0.006, single_qudit_gates=("I",),
                    two_qudit_gates=("CNOT", "CNOT_INV"))
    return [
        NoiseModel.code_capacity(q, 0.01),
        NoiseModel.phenomenological(q, 0.01, 0.02),
        NoiseModel.circuit_level(q, 0.003),
        NoiseModel.circuit_level(q, 0.003, two_qudit="N2"),
        NoiseModel.standard(q, **standard),
        NoiseModel.standard(q, **standard, two_qudit_channel=False,
                            single_qudit_noise_gate_target="control"),
        NoiseModel.standard(q, **standard, two_qudit_channel=False,
                            single_qudit_noise_gate_target="target", two_qudit_gate_channel="phase"),
        # Noise before a two-qudit gate, on one kind only, a zero probability, and idle noise alone.
        NoiseModel(q, gates={"CNOT": GateNoise(Channel("dep", 0.01, True), "before"),
                             "M": GateNoise(Channel("flip", 0.0), "before"),
                             "RESET": GateNoise(Channel("phase", 0.02), "before")},
                   idle=IdleNoise({"default": Channel("flip", 0.03)})),
        NoiseModel(q),
    ]


@pytest.mark.parametrize("q", SMALL + LARGE)
def test_build_and_apply_equal_per_gate_path(q):
    for code in _codes(q):
        for rounds in (0, 1, 3, "d"):
            exp = LogicalErrorRate(q, rounds=rounds)
            clean = exp.build(code)
            _assert_same(clean, _reference_build(exp, code))
            if rounds == 1 and code.label != "surface_L3":
                continue                               # one round adds nothing for the models
            for model in _models(q):
                _assert_same(model.apply(clean), _reference_apply(model, clean))


@pytest.mark.parametrize("q", (3,) + LARGE)
def test_larger_distance_equal_per_gate_path(q):
    code = surface_code(9, q)
    exp = LogicalErrorRate(q, rounds="d")
    clean = exp.build(code)
    _assert_same(clean, _reference_build(exp, code))
    for model in (NoiseModel.circuit_level(q, 0.003, two_qudit="N2"),
                  NoiseModel.circuit_level(q, 0.003)):
        _assert_same(model.apply(clean), _reference_apply(model, clean))


def _mixed_circuit(q):
    """Gates the memory circuit does not have, noise already present, and repeated parameters."""
    c = Circuit(6, q)
    c.add_gate("H", [0, 1, 2])
    c.add_gate("N1", [0, 1], noise_channel="f", prob=0.1)
    c.add_gate("N1", 2, noise_channel="f", prob=0.1)
    c.add_gate("N1", 3, noise_channel="p", prob=0.1)
    c.add_gate("CNOT", [0, 1], [3, 4])
    c.add_gate("N2", 0, 3, prob=0.2)
    c.add_gate("N2", 1, 4, prob=0.2)
    c.add_gate("CZ", 2, 5)
    c.add_gate("H", 5)
    c.add_gate("TICK")
    for a in (1, q - 1, 1):
        c.add_gate("MUL", [0, 1], a=a)
    c.add_gate("SWAP", 0, 1)
    c.add_gate("CNOT_INV", 1, 0)
    c.add_gate("X", 3)
    c.add_gate("DETECTOR", expr="0", label="between")
    c.add_gate("X", 4)
    c.add_gate("TICK")
    c.add_gate("TICK")
    c.add_gate("M", [0, 3])
    c.add_gate("RESET", 3)
    c.add_gate("M_X", 1) if q > 2 else c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-3]")
    return c


@pytest.mark.parametrize("q", SMALL + LARGE)
def test_apply_on_a_mixed_circuit(q):
    c = _mixed_circuit(q)
    before = _ops(c)
    gates = {"H": GateNoise(Channel("dep", 0.01), "after"),
             "X": GateNoise(Channel("phase", 0.02), "before"),
             "MUL": GateNoise(Channel("flip", 0.03), "after"),
             "CNOT": GateNoise(Channel("dep", 0.04, True), "after"),
             "CNOT_INV": GateNoise(Channel("dep", 0.04, False), "before", "both"),
             "CZ": GateNoise(Channel("flip", 0.05, False), "after", "target"),
             "SWAP": GateNoise(Channel("phase", 0.06, False), "after", "control"),
             "M": GateNoise(Channel("flip", 0.07), "before"),
             "RESET": GateNoise(Channel("flip", 0.08), "after")}
    for idle in (IdleNoise(), IdleNoise({"default": Channel("dep", 0.001)}),
                 IdleNoise({"default": Channel("dep", 0.001), "measurement": Channel("flip", 0.002)})):
        model = NoiseModel(q, gates=gates, idle=idle)
        _assert_same(model.apply(c), _reference_apply(model, c))
    assert _ops(c) == before                           # the input is not changed
    # Without TICKs there are no layers, so no idle noise.
    flat = Circuit(6, q)
    flat.operations = [op for op in c.operations if op.name != "TICK"]
    model = NoiseModel(q, gates=gates, idle=IdleNoise({"default": Channel("dep", 0.001)}))
    _assert_same(model.apply(flat), _reference_apply(model, flat))


def _variants_circuit(q, repeats):
    """Parameters that are equal under == but not identical, each many times, so they get grouped."""
    variants = [("N1", {"prob": 0.1}), ("N1", {"noise_channel": "d", "prob": 0.1}),
                ("N1", {"prob": np.float64(0.1)}), ("N1", {"prob": 1}), ("N1", {"prob": 1.0}),
                ("N1", {"prob": True}), ("N1", {"prob": 0}), ("N1", {"prob": 0.0}),
                ("N1", {"prob": -0.0}), ("N1", {"prob": np.float64(-0.0)}),
                ("N1", {"prob": np.float64(0.0)}), ("N1", {"prob": np.float32(0.5)}), ("N1", {"prob": 0.5}),
                ("MUL", {"a": 1}), ("MUL", {"scalar": 1}), ("MUL", {"a": "1"}), ("MUL", {"a": 1.0}),
                ("MUL", {"a": np.int64(1)}), ("H", {}), ("H", {"label": (1, 2)}),
                ("H", {"label": (1.0, 2)}), ("H", {"label": None}), ("H", {"label": float("nan")})]
    c = Circuit(4, q)
    for r in range(repeats):
        for i, (name, params) in enumerate(variants):
            c.add_gate(name, (i + r) % 4, **params)
    return c


@pytest.mark.parametrize("q", (3, 5) + LARGE)
def test_apply_keeps_value_types_and_key_order(q):
    c = _variants_circuit(q, 30)
    assert [list(op.params.items()) for op in c.operations[:3]] == [
        [("prob", 0.1), ("noise_channel", "d")], [("noise_channel", "d"), ("prob", 0.1)],
        [("prob", 0.1), ("noise_channel", "d")]]
    for model in (NoiseModel(q), NoiseModel.code_capacity(q, 0.0),
                  NoiseModel(q, gates={"H": GateNoise(Channel("dep", 0.01), "after"),
                                       "MUL": GateNoise(Channel("flip", 0.02), "before")})):
        got, expected = model.apply(c), _reference_apply(model, c)
        _assert_same(got, expected)
        # The grouped route was taken: instructions share their params dicts.
        assert len({id(op.params) for op in got.operations}) < len(got.operations) / 3
        # -0.0 and nan are kept as they are.
        zeros = lambda circuit: [(type(op.params["prob"]), str(op.params["prob"]))
                                 for op in circuit.operations
                                 if isinstance(op.params.get("prob"), (float, np.floating))
                                 and op.params["prob"] == 0]
        assert zeros(got) == zeros(expected)
        assert {(float, "-0.0"), (float, "0.0"), (np.float64, "-0.0"), (np.float64, "0.0")} <= set(zeros(got))
    # The reviewer's three instructions, which take the gate by gate route.
    small = Circuit(3, q)
    small.add_gate("N1", 0, prob=0.1)
    small.add_gate("N1", 1, noise_channel="d", prob=0.1)
    small.add_gate("N1", 2, prob=np.float64(0.1))
    _assert_same(NoiseModel.code_capacity(q, 0.0).apply(small),
                 _reference_apply(NoiseModel.code_capacity(q, 0.0), small))


@pytest.mark.parametrize("q", (3, 2147483629))
def test_apply_with_all_different_params_costs_what_the_per_gate_path_costs(q):
    """Grouping once compared every new params dict with all earlier ones: 50 times slower here."""
    n = 4000
    p = np.random.default_rng(0).uniform(1e-4, 1e-2, n)
    c = Circuit(n, q)
    for _ in range(3):
        for i in range(n):
            c.add_gate("N1", i, prob=float(p[i]))
        c.add_gate("TICK")
    for i in range(n):                                 # the same again with gates that get noise
        c.add_gate("H", i, label=i)
    model = NoiseModel.circuit_level(q, 0.003, two_qudit="N2")
    model.gates["H"] = GateNoise(Channel("dep", 0.01), "after")

    def best(f):
        times = []
        for _ in range(3):
            start = time.perf_counter()
            result = f()
            times.append(time.perf_counter() - start)
        return min(times), result

    reference_time, expected = best(lambda: _reference_apply(model, c))
    apply_time, got = best(lambda: model.apply(c))
    _assert_same(got, expected)
    assert apply_time < 2.5 * reference_time + 0.05


def test_build_needs_only_the_z_logicals():
    q = 5
    for code in _codes(q):
        lz = code.logical_z_matrix()
        assert code._logicals is None                  # L_X was not computed
        assert lz is code.logical_z_matrix()
        LogicalErrorRate(q, rounds=1).build(code)
        assert code._logicals is None
        lx, lz_again = code.logical_matrices()
        assert lz_again is lz and lz.dtype == np.int64 and lz.shape == (code.k, code.n)
    # A code asked for both first gives the same L_Z afterwards.
    code = surface_code(4, q)
    assert code.logical_matrices()[1] is code.logical_z_matrix()


def test_apply_keeps_a_shared_prob_dist():
    q = 2
    dist = np.zeros(q ** 4)
    dist[0], dist[3] = 0.5, 0.5
    c = Circuit(4, q)
    c.add_gate("N2", [0, 1], [2, 3], prob_dist=dist)
    c.add_gate("N2", 0, 1, prob_dist=dist.copy())
    c.add_gate("CNOT", 0, 1)
    model = NoiseModel.circuit_level(q, 0.01, two_qudit="N2")
    _assert_same(model.apply(c), _reference_apply(model, c))


def test_apply_errors_are_those_of_the_per_gate_path():
    q = 3
    c = Circuit(3, q)
    c.add_gate("CNOT", [0, 1], [1, 2])
    bad = NoiseModel(q, gates={"CNOT": GateNoise(Channel("flip", 0.1, True), "after")})
    with pytest.raises(NoiseModelError, match="two-qudit depolarizing") as expected:
        _reference_apply(bad, c)
    with pytest.raises(NoiseModelError) as got:
        bad.apply(c)
    assert str(got.value) == str(expected.value)
    with pytest.raises(NoiseModelError, match="dimension"):
        NoiseModel.code_capacity(5, 0.1).apply(c)
    # Instructions that add_gate refuses: a repeated qudit, and a gate without its qudit.
    model = NoiseModel.circuit_level(q, 0.01)
    for field, value in (("target_index", 0), ("qudit_index", None)):
        broken = Circuit(3, q)
        broken.add_gate("CNOT", [0, 1], [1, 2])
        setattr(broken.operations[0], field, value)
        with pytest.raises(ValueError) as expected:
            _reference_apply(model, broken)
        with pytest.raises(ValueError) as got:
            model.apply(broken)
        assert str(got.value) == str(expected.value)
    zero_check = CSSCode(q, np.zeros((0, 3), dtype=int), [[1, 2, 0], [0, 0, 0]])
    exp = LogicalErrorRate(q, rounds=0)
    with pytest.raises(ValueError, match="empty detector"):
        _reference_build(exp, zero_check)
    with pytest.raises(ValueError, match="empty detector"):
        exp.build(zero_check)


@pytest.mark.parametrize("q", (3,) + LARGE)
def test_large_distance_circuit_in_seconds(q):
    """d = 25 has 255,728 operations, and the time does not depend on q."""
    start = time.perf_counter()
    code = surface_code(25, q)
    clean = LogicalErrorRate(q, rounds="d").build(code)
    noisy = NoiseModel.circuit_level(q, 0.003, two_qudit="N2").apply(clean)
    elapsed = time.perf_counter() - start
    assert not code._dense
    assert (len(clean.operations), len(noisy.operations)) == (135702, 255728)
    assert elapsed < 20


def test_shepherd_uses_sdims_pause_of_the_collector():
    """One lock for both packages, or their overlapping pauses could leave the collector off."""
    import sdim._gc
    from shepherd import noise_model
    from shepherd.benchmarking import ler
    assert ler._gc_paused is noise_model._gc_paused is sdim._gc._gc_paused
