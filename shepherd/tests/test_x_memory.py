"""
The X-basis memory of the ler experiment (basis="X").

Oracles:

1. Hand algebra on the tableau. The data is shifted to |r> before the circuit's first gate, so
   after the Hadamard that prepares |+> it holds Z^r |+>. Every X check X^h then reads -h.r,
   every round alike, and the final X-basis readout (H then M) reads -r. The detectors and
   observables follow from these values and from H_X and the X logicals alone.
2. The DEM of code capacity phase noise. A phase on data qudit j flips the final detectors and
   the observables by a multiple of column j of H_X and of the X logicals.
3. Symmetry. The X memory of a code is the Hadamard conjugate of the Z memory of the code with
   H_X and H_Z exchanged, and the Hadamard maps the Z classes of a Pauli channel to the X
   classes. So the two DEMs agree as sets of subgroup mechanisms (probability and span), with a
   Z-biased model on the X memory against the X-biased model on the Z memory.
4. Physics. A Z-biased model gives the Z memory a much lower logical error rate than the X
   memory on a surface code: the Z memory sees only the depolarizing share p / bias of the gate
   noise and the outcome flips, while the X memory sees the Z part too.
"""

from __future__ import annotations

import random
import time

import numpy as np
import pytest
from sdim import Circuit
from sdim.dem import DetectorErrorModel

from shepherd.benchmarking.ler import LogicalErrorRate, z_memory_circuit
from shepherd.codes.css import CSSCode, hgp, lacross_checks, repetition_code, surface_code
from shepherd.decoder import Decoder
from shepherd.noise_model import NoiseModel
from shepherd.studies import STUDIES
from test_coefficient_layout import _annotations, _random_code, _records, _with_prefix

LARGE = (65537, 1000003, 2147483629)
LAYOUTS = ("repeat", "multiply")


def _builtin_codes(q):
    return [surface_code(3, q), repetition_code(5, q),
            hgp(lacross_checks(6, 2), lacross_checks(5, 2), q, distance=3, label="lacross")]


def _swapped(code: CSSCode) -> CSSCode:
    return CSSCode(code.dimension, code.H_Z_sparse, code.H_X_sparse, distance=code.distance)


def _shift(r):
    def prefix(out: Circuit):
        for j in np.flatnonzero(r):
            out.add_gate("X", int(j))
            out.add_gate("MUL", int(j), a=int(r[j]))
    return prefix


def _check_shifted(code: CSSCode, rounds: int, layout: str, rng) -> None:
    q, n = code.dimension, code.n
    hx, lx = code.H_X, code.logical_x_rref()
    m = hx.shape[0]
    built = LogicalErrorRate(q, rounds=rounds, basis="X", coefficient_layout=layout).build(code)
    for r in (np.zeros(n, dtype=np.int64), rng.integers(0, q, size=n)):
        recs = _records(_with_prefix(built, _shift(r)))
        neg = [(-int(x)) % q for x in r]
        syndrome = [sum(int(hx[i, j]) * neg[j] for j in range(n)) % q for i in range(m)]
        assert len(recs) == rounds * m + n
        assert all(det for _, _, det in recs)
        for k in range(rounds):
            assert [v for _, v, _ in recs[k * m:(k + 1) * m]] == syndrome
        assert [v for _, v, _ in recs[rounds * m:]] == neg
        dets, obs = _annotations(built, [v for _, v, _ in recs])
        assert dets == (syndrome + [0] * (m * rounds) if rounds else syndrome)
        assert obs == [sum(int(lx[i, j]) * neg[j] for j in range(n)) % q for i in range(lx.shape[0])]
        if not r.any():
            assert not any(dets) and not any(obs)


@pytest.mark.parametrize("q", (2, 3, 5, 7))
def test_builtin_codes_read_a_phase_shifted_state(q):
    rng = np.random.default_rng(q)
    for code in _builtin_codes(q):
        for rounds in (0, 1, 3):
            _check_shifted(code, rounds, "repeat", rng)


@pytest.mark.parametrize("q", (5, 7) + LARGE)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_random_codes_read_a_phase_shifted_state(q, layout):
    rng = np.random.default_rng(q + len(layout))
    if layout == "repeat" and q > 512:
        # Coefficients far from 0 mod q need O(q) gates in this layout, which refuses them.
        with pytest.raises(ValueError, match='use coefficient_layout="multiply"'):
            LogicalErrorRate(q, rounds=1, basis="X").build(_random_code(q, 1))
        return
    for seed in (1, 2):
        for rounds in (0, 2):
            _check_shifted(_random_code(q, seed), rounds, layout, rng)


@pytest.mark.parametrize("q", (5, 7) + LARGE)
def test_layouts_leave_an_x_superposition_unchanged(q):
    # Qudits given an extra H start in |0>, a uniform superposition of X values. Each round must
    # read the X checks of the final X values, so the checks leave the X values unchanged.
    for layout in (LAYOUTS if q < 512 else ("multiply",)):
        for seed in (1, 2):
            code = _random_code(q, seed)
            n, hx = code.n, code.H_X
            m, rounds = hx.shape[0], 3
            built = LogicalErrorRate(q, rounds=rounds, basis="X", coefficient_layout=layout).build(code)
            spread = np.flatnonzero(np.random.default_rng(seed).random(n) < 0.5)
            circuit = _with_prefix(built, lambda out: [out.add_gate("H", int(j)) for j in spread])
            for shot_seed in range(3):
                random.seed(shot_seed)
                recs = _records(circuit)
                final = [v for _, v, _ in recs[rounds * m:]]
                syndrome = [sum(int(hx[i, j]) * final[j] for j in range(n)) % q for i in range(m)]
                for k in range(rounds):
                    assert [v for _, v, _ in recs[k * m:(k + 1) * m]] == syndrome
                assert all(det for _, _, det in recs[m:rounds * m])


def _rref(gens, q):
    """The reduced row echelon form mod q of sparse generator dicts, as a tuple of rows."""
    cols = sorted({t for g in gens for t in g})
    rows = [[g.get(t, 0) % q for t in cols] for g in gens]
    r = 0
    for c in range(len(cols)):
        piv = next((i for i in range(r, len(rows)) if rows[i][c]), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        inv = pow(rows[r][c], -1, q)
        rows[r] = [v * inv % q for v in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][c]:
                f = rows[i][c]
                rows[i] = [(a - f * b) % q for a, b in zip(rows[i], rows[r])]
        r += 1
    return tuple(tuple((cols[j], v) for j, v in enumerate(row) if v) for row in rows[:r])


def _canonical(circuit: Circuit):
    """The DEM of `circuit` as sizes and a sorted list of (probability, span) per mechanism."""
    dem = DetectorErrorModel.from_circuit(circuit)
    assert all(mech.table is None for mech in dem.mechanisms)
    return (dem.num_detectors, dem.num_observables,
            sorted((float(f"{mech.probability:.12g}"), _rref(mech.generators, dem.dimension))
                   for mech in dem.mechanisms))


@pytest.mark.parametrize("q", (2, 3, 5, 7))
def test_noiseless_dem_is_empty_and_phase_faults_flip_their_columns(q):
    for code in _builtin_codes(q):
        for rounds in (0, 2):
            clean = LogicalErrorRate(q, rounds=rounds, basis="X").build(code)
            dem = DetectorErrorModel.from_circuit(clean)
            assert dem.mechanisms == []
            assert dem.num_detectors == code.H_X.shape[0] * (rounds + 1)
        noisy = z_memory_circuit(code, p=0.01, basis="X")
        dem = DetectorErrorModel.from_circuit(noisy, merge=False)
        hx, lx = code.H_X, code.logical_x_rref()
        m = hx.shape[0]
        assert len(dem.mechanisms) == code.n
        for j, mech in enumerate(dem.mechanisms):
            want = {i: int(hx[i, j]) for i in range(m) if hx[i, j]}
            want.update({m + k: int(lx[k, j]) for k in range(lx.shape[0]) if lx[k, j]})
            assert _rref(mech.generators, q) == _rref([want], q)
        # A shift on I does nothing to the X memory.
        shift = NoiseModel.code_capacity(q, 0.01).apply(LogicalErrorRate(q, basis="X").build(code))
        assert DetectorErrorModel.from_circuit(shift).mechanisms == []


def _symmetry_cases(q):
    rng = np.random.default_rng(q)
    codes = [surface_code(3, q), surface_code(4, q)]
    if q >= 5:
        codes.append(hgp(rng.integers(1, q, size=(2, 3)), rng.integers(1, q, size=(2, 4)), q,
                         distance=None))
    models = [(NoiseModel.circuit_level(q, 0.01),) * 2,
              (NoiseModel.circuit_level(q, 0.01, two_qudit="N2"),) * 2,
              (NoiseModel.biased_circuit_level(q, 0.01, 10, axis="Z"),
               NoiseModel.biased_circuit_level(q, 0.01, 10, axis="X"))]
    return codes, models


@pytest.mark.parametrize("q", (2, 3, 5, 7, 65537))
def test_x_memory_is_the_conjugated_z_memory_of_the_swapped_code(q):
    codes, models = _symmetry_cases(q)
    for code in codes:
        swapped = _swapped(code)
        small = all(abs(int(v) if int(v) <= q // 2 else int(v) - q) <= 256
                    for v in code.H_X_sparse.vals.tolist() + code.H_Z_sparse.vals.tolist())
        for layout in (LAYOUTS if small else ("multiply",)):
            ex = LogicalErrorRate(q, rounds=2, basis="X", coefficient_layout=layout)
            ez = LogicalErrorRate(q, rounds=2, coefficient_layout=layout)
            for mx, mz in models:
                assert (_canonical(ex.noise_model(mx).apply(ex.build(code)))
                        == _canonical(ez.noise_model(mz).apply(ez.build(swapped))))
        layout = "repeat" if small else "multiply"
        for rounds in (0, 2):
            assert (_canonical(z_memory_circuit(code, p=0.02, rounds=rounds, basis="X",
                                                coefficient_layout=layout))
                    == _canonical(z_memory_circuit(swapped, p=0.02, rounds=rounds,
                                                   coefficient_layout=layout)))


def _ler(circuit: Circuit, shots: int, seed: int) -> int:
    dem = DetectorErrorModel.from_circuit(circuit)
    dets, obs = dem.sample(shots, seed=seed)
    predicted = Decoder.create("union_find").compile_decoder_for_dem(dem).decode_shots(dets)
    return int(np.any(np.asarray(predicted) % dem.dimension != np.asarray(obs) % dem.dimension,
                      axis=1).sum())


def test_z_bias_hurts_the_x_memory_and_spares_the_z_memory():
    q, shots = 3, 4000
    code = surface_code(3, q)
    model = NoiseModel.biased_circuit_level(q, 0.006, 100, axis="Z")
    errors = {}
    for basis in ("Z", "X"):
        exp = LogicalErrorRate(q, rounds="d", basis=basis)
        errors[basis] = _ler(model.apply(exp.build(code)), shots, seed=7)
    assert errors["X"] > 10 * max(errors["Z"], 1), errors


def test_unknown_basis_is_refused():
    with pytest.raises(ValueError, match="basis must be 'Z' or 'X'"):
        LogicalErrorRate(3, basis="Y")
    with pytest.raises(ValueError, match="basis must be 'Z' or 'X'"):
        z_memory_circuit(surface_code(3, 3), p=0.01, basis="z")


def test_metadata_records_the_basis():
    code = surface_code(3, 3)
    assert LogicalErrorRate(3, rounds=1).metadata(code)["basis"] == "Z"
    meta = LogicalErrorRate(3, rounds=1, basis="X", coefficient_layout="multiply").metadata(code)
    assert meta == {"experiment": "ler", "rounds": 1, "basis": "X",
                    "coefficient_layout": "multiply"}


def test_x_memory_study_builds():
    study = STUDIES["surface_biased_z_xmem"]
    assert dict(study.experiment_params)["basis"] == "X"
    pts = study.points(where={"q": [3], "n": [13]})
    assert pts and all(pt.metadata["basis"] == "X" for pt in pts)
    assert all(pt.metadata["noise"] == "circuit_biased_independent" for pt in pts)


def _build_time(code, layout, repeats=3):
    """The best of `repeats` timed builds, per operation of the circuit."""
    exp = LogicalErrorRate(code.dimension, rounds=3, basis="X", coefficient_layout=layout)
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        circuit = exp.build(code)
        best = min(best, time.perf_counter() - start)
    return best / len(circuit.operations)


@pytest.mark.parametrize("q", LARGE)
def test_build_is_flat_in_q_and_linear_in_operations(q):
    for layout in LAYOUTS:
        small = _build_time(surface_code(15, 7), layout)
        at_q = _build_time(surface_code(15, q), layout)
        assert at_q < 3 * small + 1e-6, (layout, small, at_q)
    per_op = [_build_time(surface_code(L, q), "multiply") for L in (9, 25)]
    assert per_op[1] < 3 * per_op[0] + 1e-6, per_op
    seeded = _random_code(q, 1)
    assert _build_time(seeded, "multiply") < 1e-3


def _flip_study(noise, rounds):
    from shepherd.study import Study
    return Study(name="u", description="u", experiment="ler",
                 experiment_params={"rounds": rounds, "basis": "X"},
                 codes=lambda: [surface_code(5, 3)], noise=noise, ps=[0.05],
                 max_shots=1000, max_errors=100)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_shift_noise_on_the_data_is_refused_in_the_x_basis(layout):
    for model in (NoiseModel.code_capacity(3, 0.05), NoiseModel.phenomenological(3, 0.05)):
        exp = LogicalErrorRate(3, rounds=1, basis="X", coefficient_layout=layout)
        with pytest.raises(ValueError, match="cannot see the shift"):
            exp.noise_model(model)
        # The Z basis takes them as before.
        assert LogicalErrorRate(3, coefficient_layout=layout).noise_model(model).gate("I") == model.gate("I")
    for noise, rounds in ((NoiseModel.code_capacity, 0), (NoiseModel.phenomenological, "d")):
        with pytest.raises(ValueError, match="cannot see the shift"):
            _flip_study(noise, rounds).points()
    # Depolarizing and biased noise on I pass unchanged.
    for model in (NoiseModel.circuit_level(3, 0.01),
                  NoiseModel.biased_circuit_level(3, 0.01, 100, axis="Z")):
        exp = LogicalErrorRate(3, rounds=1, basis="X")
        assert exp.noise_model(model) is model
    pts = _flip_study(lambda q, p: NoiseModel.biased_circuit_level(q, p / 10, 10), 1).points()
    assert pts[0].task.detector_error_model.mechanisms


def test_h_inv_gets_the_rule_of_h_in_the_x_basis():
    q = 3
    model = NoiseModel.standard(q, p_1q=0.001, p_2q=0.01, p_meas=0.01, p_reset=0.01, p_idle=0.001)
    assert "H" in model.gates and "H_INV" not in model.gates
    code = surface_code(3, q)
    x = LogicalErrorRate(q, rounds=1, basis="X")
    charged = x.noise_model(model)
    assert charged.gate("H_INV") == model.gate("H")
    assert charged.fingerprint() != model.fingerprint()
    noisy = charged.apply(x.build(code)).operations
    for name in ("H", "H_INV"):
        count = sum(op.name == name for op in noisy)
        noise_next = sum(a.name == name and b.name == "N1" for a, b in zip(noisy, noisy[1:]))
        assert count and noise_next == count, name
    # The Z basis keeps the model, so its ids do not change.
    assert LogicalErrorRate(q, rounds=1).noise_model(model) is model
    # A model with its own H_INV entry keeps it.
    own = NoiseModel(q, {**model.gates, "H_INV": model.gate("M")}, model.idle, model.name)
    assert x.noise_model(own).gate("H_INV") == model.gate("M")
