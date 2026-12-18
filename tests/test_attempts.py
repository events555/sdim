"""
Tests of sdim.attempts: the stage rule, the acceptance proof of MAGIC.md section 25.2, the law of
sample_until_accept (25.3), its stream contract (25.4), and agreement with xtim at q = 2.

Exact laws come from the statevector oracle (circuits with T gates) and from tests/_law.py
(Clifford circuits). Statistical tests are z-tests with |z| < 5, a false alarm rate below 6e-7 per
test, and chi-square tests at significance 1e-6.
"""

from __future__ import annotations

import functools
import json
import math
import pickle
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from sdim import Circuit
from sdim.attempts import (ACCEPT, AttemptProgram, AttemptRefusal, UntilAccept, compile_attempts,
                           sample_until_accept)
from sdim.examples import example_stages, list_examples, load_example
from sdim.examples._builders import encoded_magic_state, magic_state_verification

from . import _law
from . import _statevector as sv

LARGE = (65537, 1000003, 2147483629)
TESTDATA = Path(__file__).parent / "testdata" / "xtim"
Z = 5.0


# ------------------------------------------------------------------------------------------------ helpers
def _with_noise(base: Circuit, spots: list) -> Circuit:
    """base with noise gates inserted: spots is a list of (index after which, name, qudits, params)."""
    out = Circuit(base.num_qudits, base.dimension)
    extra = {}
    for after, name, qudits, params in spots:
        extra.setdefault(after, []).append((name, qudits, params))
    for i, instr in enumerate(base.operations):
        out.operations.append(instr)
        for name, qudits, params in extra.get(i, []):
            out.add_gate(name, *qudits, **params)
    return out


def _small(d: int, clifford: bool, p: float = 0.08) -> Circuit:
    """Two checks of T|+> (or P|+>) with three noise gates: few enough branches for the oracle."""
    base = magic_state_verification(d, rounds=2, p=0, clifford=clifford)
    names = [op.name for op in base.operations]
    first_t = names.index("P" if clifford else "T")
    first_cnot = names.index("CNOT")
    second_mx = [i for i, n in enumerate(names) if n == "M_X"][1]
    # At q = 7 a flip channel on the state keeps the oracle's branches few (q in place of q**2).
    first = {"prob": p, "noise_channel": "f"} if d >= 7 else {"prob": p}
    return _with_noise(base, [(first_t, "N1", (0,), first),
                              (first_cnot, "N1", (1,), {"prob": p / 2, "noise_channel": "f"}),
                              (second_mx - 1, "N1", (1,), {"prob": p, "noise_channel": "p"})])


@functools.lru_cache(maxsize=None)
def _small_law(d: int, clifford: bool) -> tuple:
    """(circuit, its exact law) of `_small` at p = 0.15, computed once per session."""
    c = _small(d, clifford, p=0.15)
    return c, _exact_law(c)


def _exact_law(circuit: Circuit) -> np.ndarray:
    if any(op.name in ("T", "T_INV") for op in circuit.operations):
        return sv.detector_law(circuit, max_branches=2_000_000)
    return _law.circuit_law(circuit)


def _stage_law(law: np.ndarray, stage: list, n_det: int) -> tuple:
    """(P(accept), [P(abort at stage k)]) of an exact law over (detectors, observables)."""
    n_st = max(stage) + 1 if stage else 0
    order = sorted((s, j) for j, s in enumerate(stage) if s >= 0)
    acc, ab = 0.0, [0.0] * n_st
    for idx in zip(*np.nonzero(law)):
        p = float(law[idx])
        first = next((s for s, j in order if idx[j] != 0), None)
        if first is None:
            acc += p
        else:
            ab[first] += p
    return acc, ab


def _reference_rule(stages: np.ndarray, rows: int, min_round) -> tuple:
    """The round rule of section 25.3 on a classified stream, written plainly."""
    attempts = [0] * rows
    pend = list(range(rows))
    drawn = accepted = 0
    log = {r: [] for r in range(rows)}
    while pend:
        L = len(pend)
        m = min(4096, -(-24 * (drawn + 2) // (accepted + 1))) if min_round == "auto" else min_round
        q = max(1, -(-m // L))
        still = []
        for i, row in enumerate(pend):
            own = stages[drawn + i * q: drawn + (i + 1) * q]
            done = False
            for s in own:
                attempts[row] += 1
                log[row].append(int(s))
                if s == ACCEPT:
                    done = True
                    break
            if done:
                accepted += 1
            else:
                still.append(row)
        drawn += L * q
        pend = still
    return attempts, log, drawn


# ------------------------------------------------------------------------------------------------ stages
@pytest.mark.parametrize("d", [2, 3, 5, 7])
def test_classify_is_the_first_rejecting_stage(d):
    c = magic_state_verification(d, rounds=3, clifford=True)
    stage = [2, -1, 0]
    prog = compile_attempts(c, stage)
    rng = np.random.default_rng(d)
    det = rng.integers(0, d, size=(500, 3)) * (rng.random((500, 3)) < 0.4)
    got = prog.classify(det)
    for row, g in zip(det, got):
        rejecting = [stage[j] for j in range(3) if stage[j] >= 0 and row[j] % d]
        assert g == (min(rejecting) if rejecting else ACCEPT)
    # Any representative of a residue: negative values and multiples of q.
    assert np.array_equal(prog.classify(det - d), got)
    assert np.array_equal(prog.classify((det + d).astype(np.uint64)), got)


def test_stage_map_refusals():
    c = magic_state_verification(3, rounds=3, clifford=True)
    for bad in ([0, 1], [[0, 1, 2]], [0.0, 1.0, 2.0], [True, False, True], [0, -2, 1], [0, 1, 255]):
        with pytest.raises(AttemptRefusal) as e:
            compile_attempts(c, bad)
        assert e.value.code == "ATTEMPT_STAGE_MAP"
    with pytest.raises(AttemptRefusal, match="ATTEMPT_STAGE_MAP"):
        compile_attempts(c, [0, 1, 2], num_stages=2)
    prog = compile_attempts(c, [0, -1, 0], num_stages=4)
    assert prog.num_stages == 4
    assert compile_attempts(c, [-1, -1, -1]).num_stages == 0
    with pytest.raises(ValueError):
        prog.stage_of_detector[0] = 3


# ------------------------------------------------------------------------------------------------ the proof
def _enumerated_harmless(prog: AttemptProgram) -> list:
    """h_m by listing every outcome of every mechanism (q**r coefficient vectors, or the table rows)."""
    mdl, d = prog.model, prog.dimension
    checked = set(np.flatnonzero(prog.stage_of_detector >= 0).tolist())
    out = []
    if prog.backend == "dem":
        for mech in mdl.mechanisms:
            def harmful(coefs):
                tot = {}
                for c, g in zip(coefs, mech.generators):
                    for k, v in g.items():
                        tot[k] = (tot.get(k, 0) + c * v) % d
                return any(tot.get(k, 0) for k in checked)
            out.append(_h_of(mech.probability, mech.table, len(mech.generators), d, harmful))
        return out
    an = mdl.analysis
    live = [any(t in checked for t in an.img(g)) for g in range(an.num_axes)]
    for m in range(mdl.num_mechanisms):
        def harmful(coefs, m=m):
            f, tau = mdl.fault(m, list(coefs))
            return any(f.get(k, 0) for k in checked) or any(v for g, v in tau.items() if live[g])
        out.append(_h_of(mdl.probability[m], mdl.table(m), len(mdl.rows(m)), d, harmful))
    return out


def _h_of(p, table, r, d, harmful) -> Fraction:
    p = Fraction(float(p))
    if table is None:
        good = sum(1 for c in product(range(d), repeat=r) if not harmful(c))
        return 1 - p + p * Fraction(good, d ** r)
    rows = list(zip(table.coefficients.tolist(), table.probabilities.tolist()))
    total = sum((Fraction(float(pk)) for _, pk in rows if pk > 0), Fraction(0))
    good = sum((Fraction(float(pk)) for coefs, pk in rows if pk > 0 and not harmful(coefs)), Fraction(0))
    return min(Fraction(1), 1 - p + p * good / total)


@pytest.mark.parametrize("d", [2, 3, 5, 7])
def test_harmless_probability_matches_enumeration(d):
    circuits = [load_example("magic_state_verification_clifford", d), load_example("magic_state_verification", d),
                encoded_magic_state(d, size=2, rounds=1)]
    # A general Pauli channel gives a table mechanism.
    t = magic_state_verification(d, rounds=2, p=0, clifford=d == 2)
    names = [op.name for op in t.operations]
    table = {"X": 0.05, "Z": 0.02, "XZ": 0.01} if d == 2 else {"X": 0.05, "Z2": 0.02, "XZ": 0.01}
    circuits.append(_with_noise(t, [(names.index("CNOT"), "N1", (0,), {"pauli_probs": table})]))
    for c in circuits:
        stages = example_stages(c)
        for stage in (stages, [s if j % 2 else -1 for j, s in enumerate(stages)]):
            prog = compile_attempts(c, stage)
            assert list(prog.harmless) == _enumerated_harmless(prog)
            assert all(h > 0 for h in prog.harmless)


@pytest.mark.parametrize("d", [2, 3, 5, 7])
def test_bound_is_below_the_exact_acceptance(d):
    for clifford in (True, False):
        c, law = _small_law(d, clifford)
        stage = [0, 1]
        prog = compile_attempts(c, stage)
        a, _ = _stage_law(law, stage, 2)
        assert 0 < prog.accept_lower_bound <= a + 1e-12
        assert math.isclose(prog.log10_accept_lower_bound, math.log10(prog.accept_lower_bound), rel_tol=1e-12)
        # With no detector checked every attempt is accepted, and the bound is 1.
        assert compile_attempts(c, [-1, -1]).accept_lower_bound == 1.0


@pytest.mark.parametrize("d", [2, 3, 5])
def test_forced_table_is_refused(d):
    base = magic_state_verification(d, rounds=1, p=0, clifford=True)
    names = [op.name for op in base.operations]
    c = _with_noise(base, [(names.index("M_X") - 1, "N1", (1,), {"pauli_probs": {"Z": 1.0}})])
    with pytest.raises(AttemptRefusal) as e:
        compile_attempts(c, [0])
    assert e.value.code == "ATTEMPT_ACCEPT_NOT_PROVABLE" and e.value.mechanism >= 0
    assert pickle.loads(pickle.dumps(e.value)).code == "ATTEMPT_ACCEPT_NOT_PROVABLE"
    # The same mechanism is harmless when its detector is not checked.
    assert compile_attempts(c, [-1]).accept_lower_bound == 1.0


@pytest.mark.parametrize("d", [2, 3, 5])
def test_forced_subgroup_is_accepted(d):
    """A subgroup mechanism with probability 1 adds 0 with probability q**-k: P(accept) > 0 is proven."""
    from sdim.dem import DetectorErrorModel, ErrorMechanism
    dem = DetectorErrorModel(d, 2, 0, [ErrorMechanism(1.0, [{0: 1}, {1: 1}]), ErrorMechanism(0.25, [{0: 1, 1: 1}])])
    prog = compile_attempts(dem, [0, 1])
    assert prog.harmless == (Fraction(1, d * d), 1 - Fraction(1, 4) + Fraction(1, 4) / d)
    res = sample_until_accept(prog, 3000, seed=11, min_round="auto")
    # Mechanism 0 is uniform on Z_q^2 when it fires, so the total is uniform and P(accept) = q**-2 exactly,
    # above the bound, which counts only the harmless outcomes of each mechanism.
    a = 1 / d ** 2
    assert float(prog.harmless[0] * prog.harmless[1]) <= a
    mean, var = 1 / a, (1 - a) / a ** 2
    z = (res.attempts.mean() - mean) / math.sqrt(var / 3000)
    assert abs(z) < Z


# ------------------------------------------------------------------------------------------------ the law
@pytest.mark.parametrize("d", [2, 3, 5, 7])
def test_attempts_follow_the_exact_law(d):
    rows = 20_000
    for clifford in (True, False):
        c, law = _small_law(d, clifford)
        stage = [0, 1]
        a, ab = _stage_law(law, stage, 2)
        prog = compile_attempts(c, stage)
        res = sample_until_accept(prog, rows, seed=1000 + d, min_round="auto")
        assert np.array_equal(res.attempts, res.aborts.sum(axis=1) + 1)
        z = (res.attempts.mean() - 1 / a) / math.sqrt((1 - a) / a ** 2 / rows)
        assert abs(z) < Z, (d, clifford, z)
        # Given the total aborts, the stages are multinomial with probabilities ab / (1 - a).
        total = int(res.aborts.sum())
        expected = np.array(ab) / (1 - a) * total
        stat = float(((res.aborts.sum(axis=0) - expected) ** 2 / expected).sum())
        assert _law.chi_square_survival(stat, len(ab) - 1) > 1e-6, (d, clifford, stat)
        # The attempt counts are geometric: compare the histogram of the first 6 values.
        counts = np.bincount(res.attempts, minlength=8)[1:7]
        probs = np.array([(1 - a) ** (t - 1) * a for t in range(1, 7)])
        keep = probs * rows > 20
        stat = float(((counts[keep] - probs[keep] * rows) ** 2 / (probs[keep] * rows)).sum())
        assert _law.chi_square_survival(stat, int(keep.sum())) > 1e-6, (d, clifford, stat)


# ------------------------------------------------------------------------------------------------ the contract
@pytest.mark.parametrize("d", [3, 2147483629])
@pytest.mark.parametrize("min_round", [1, 7, "auto"])
def test_rows_read_the_stream_in_order(d, min_round):
    """The result is the round rule applied to the classified stream of program.compile_sampler(seed)."""
    c = load_example("encoded_magic_state", d)
    from sdim._magic_tools import scale_noise
    c = scale_noise(c, 0.02)
    stage = example_stages(c)
    prog = compile_attempts(c, stage)
    rows = 300
    res = sample_until_accept(prog, rows, seed=[5, d], min_round=min_round)
    det, _ = prog.compile_sampler([5, d]).sample(res.drawn)
    stream = prog.classify(det)
    attempts, log, drawn = _reference_rule(stream, rows, min_round)
    assert res.drawn == drawn and res.attempts.tolist() == attempts
    for r in range(rows):
        want = np.bincount([s for s in log[r] if s != ACCEPT], minlength=prog.num_stages)
        assert res.aborts[r].tolist() == want.tolist()
    if min_round == 1:
        assert res.drawn == int(res.attempts.sum())


@pytest.mark.parametrize("d", [3, 2147483629])
def test_round_rule_contract(d, monkeypatch):
    import sdim.attempts as A
    c = load_example("magic_state_verification", d)
    prog = compile_attempts(c, example_stages(c), p_factor=20.0)
    base = sample_until_accept(prog, 500, seed=9, min_round="auto")
    monkeypatch.setattr(A, "_DRAW_CHUNK", 37)
    split = sample_until_accept(prog, 500, seed=9, min_round="auto")
    assert np.array_equal(base.attempts, split.attempts) and np.array_equal(base.aborts, split.aborts)
    assert base.drawn == split.drawn and split.calls > base.calls
    other = sample_until_accept(prog, 500, seed=10, min_round="auto")
    assert not np.array_equal(base.attempts, other.attempts)
    assert isinstance(base, UntilAccept)
    with pytest.raises(TypeError):
        tuple(base)


def test_argument_refusals():
    prog = compile_attempts(load_example("magic_state_verification_clifford", 2), [0, 1, 2])
    for kwargs, code in (({"seed": None}, "ATTEMPT_SEED"), ({"seed": True}, "ATTEMPT_SEED"),
                         ({"seed": -1}, "ATTEMPT_SEED"), ({"seed": 1, "min_round": 0}, "ATTEMPT_ARGUMENT"),
                         ({"seed": 1, "min_round": "fast"}, "ATTEMPT_ARGUMENT"),
                         ({"seed": 1, "min_round": True}, "ATTEMPT_ARGUMENT")):
        with pytest.raises(AttemptRefusal) as e:
            sample_until_accept(prog, 3, **kwargs)
        assert e.value.code == code
    for rows in (-1, True, 2.0):
        with pytest.raises(AttemptRefusal, match="ATTEMPT_ARGUMENT"):
            sample_until_accept(prog, rows, seed=1)
    with pytest.raises(AttemptRefusal, match="ATTEMPT_NOT_A_PROGRAM"):
        sample_until_accept(object(), 3, seed=1)
    with pytest.raises(TypeError):
        AttemptProgram()
    with pytest.raises(AttributeError):
        prog.num_stages = 5
    with pytest.raises(TypeError):
        pickle.dumps(prog)
    empty = sample_until_accept(prog, 0, seed=1)
    assert empty.attempts.shape == (0,) and empty.aborts.shape == (0, 3) and empty.drawn == empty.calls == 0
    with pytest.raises(TypeError):
        compile_attempts("H 0", [])


@pytest.mark.parametrize("d", LARGE)
def test_large_primes(d):
    """Closed forms at large q: the bound of a forced subgroup mechanism and a run of the examples."""
    from sdim.dem import DetectorErrorModel, ErrorMechanism
    dem = DetectorErrorModel(d, 1, 0, [ErrorMechanism(1.0, [{0: 1}, {0: 2}])])
    prog = compile_attempts(dem, [0])
    assert prog.harmless == (Fraction(1, d),)      # rank 1 on the checked detector
    assert math.isclose(prog.log10_accept_lower_bound, -math.log10(d))
    c = load_example("encoded_magic_state", d)
    prog = compile_attempts(c, example_stages(c), p_factor=10.0)
    res = sample_until_accept(prog, 2000, seed=3, min_round="auto")
    assert res.attempts.min() >= 1 and np.array_equal(res.attempts, res.aborts.sum(axis=1) + 1)
    assert prog.accept_lower_bound > 0


def test_every_example_compiles():
    for name in list_examples():
        for d in ((2, 3) if name.endswith("_clifford") else (3, 5)):
            c = load_example(name, d)
            prog = compile_attempts(c, example_stages(c))
            assert prog.backend == ("dem" if name.endswith("_clifford") else "magic")
            assert 0.5 < prog.accept_lower_bound < 1


# ------------------------------------------------------------------------------------------------ xtim
def _xtim_cases() -> list:
    path = TESTDATA / "attempts.json"
    return json.loads(path.read_text())["cases"] if path.exists() else []


def _z_two(m1, v1, n1, m2, v2, n2) -> float:
    return (m1 - m2) / math.sqrt(v1 / n1 + v2 / n2)


def _summary(res) -> dict:
    a = res.attempts.astype(np.float64)
    ab = res.aborts.astype(np.float64)
    return {"rows": len(a), "attempts_sum": float(a.sum()), "attempts_sq": float((a * a).sum()),
            "aborts_sum": ab.sum(axis=0).tolist(), "aborts_sq": (ab * ab).sum(axis=0).tolist()}


def _compare(case: dict, xt: dict) -> None:
    circuit = load_example(case["example"], 2)
    from sdim._magic_tools import scale_noise
    circuit = scale_noise(circuit, case["p"])
    prog = compile_attempts(circuit, case["stages"])
    ours = _summary(sample_until_accept(prog, case["rows"], seed=case["seed"], min_round="auto"))
    n1, n2 = ours["rows"], xt["rows"]

    def mv(s, key, sq, k=None):
        tot = s[key] if k is None else s[key][k]
        sqs = s[sq] if k is None else s[sq][k]
        n = s["rows"]
        m = tot / n
        return m, max(sqs / n - m * m, 1e-12) * n / (n - 1)

    m1, v1 = mv(ours, "attempts_sum", "attempts_sq")
    m2, v2 = mv(xt, "attempts_sum", "attempts_sq")
    assert abs(_z_two(m1, v1, n1, m2, v2, n2)) < Z, (case["example"], m1, m2)
    for k in range(len(ours["aborts_sum"])):
        m1, v1 = mv(ours, "aborts_sum", "aborts_sq", k)
        m2, v2 = mv(xt, "aborts_sum", "aborts_sq", k)
        assert abs(_z_two(m1, v1, n1, m2, v2, n2)) < Z, (case["example"], k, m1, m2)


@pytest.mark.parametrize("case", _xtim_cases(), ids=lambda c: c["example"])
def test_agrees_with_xtim_statistics(case):
    """Stored results of xtim.attempts.sample_until_accept (tests/testdata/xtim/make_attempts.py) at q = 2."""
    _compare(case, case["xtim"])


_XTIM_RUN = """
import xtim.attempts as A
res = A.sample_until_accept(A.compile(_args['text'], _args['stages']), _args['rows'], seed=_args['seed'],
                            min_round='auto')
a = res.attempts.astype(np.float64)
ab = res.aborts.astype(np.float64)
_out({'rows': len(a), 'attempts_sum': float(a.sum()), 'attempts_sq': float((a * a).sum()),
      'aborts_sum': ab.sum(axis=0).tolist(), 'aborts_sq': (ab * ab).sum(axis=0).tolist(), 'drawn': int(res.drawn)})
"""


@pytest.mark.parametrize("case", _xtim_cases(), ids=lambda c: c["example"])
def test_agrees_with_xtim_live(case):
    """The same comparison with a fresh run of xtim at another seed (tests/_xtim.py, SDIM_XTIM_PYTHON)."""
    from ._xtim import run_xtim
    text = (TESTDATA / f"attempts_{case['example']}.stim").read_text()
    fresh = run_xtim(_XTIM_RUN, text=text, stages=case["stages"], rows=case["rows"], seed=case["seed"] + 1)
    _compare(case, fresh)


@pytest.mark.parametrize("name", ["magic_state_verification", "encoded_magic_state", "surface_memory_t_layer"])
def test_magic_examples_at_q2(name):
    """The magic forms at q = 2 run through sdim.magic, with the bound below the sampled acceptance."""
    c = load_example(name, 2)
    prog = compile_attempts(c, example_stages(c), p_factor=10.0)
    assert prog.backend == "magic" and prog.accept_lower_bound > 0
    rows = 4000
    res = sample_until_accept(prog, rows, seed=1, min_round="auto")
    assert np.array_equal(res.attempts, res.aborts.sum(axis=1) + 1)
    # P(accept) >= bound, so the mean of the attempts, 1 / P(accept), is at most 1 / bound up to noise.
    a = prog.accept_lower_bound
    assert res.attempts.mean() < 1 / a + Z * math.sqrt((1 - a) / a ** 2 / rows)


# ------------------------------------------------------------------------------------------------ review fixes
def test_classify_reduces_every_integer_dtype_mod_q():
    """Unsigned values are reduced mod q too, and a narrow signed dtype does not overflow."""
    from sdim.dem import DetectorErrorModel, ErrorMechanism
    prog = compile_attempts(DetectorErrorModel(3, 1, 0, [ErrorMechanism(0.1, [{0: 1}])]), [0])
    for dtype in (np.uint8, np.uint16, np.uint32, np.uint64, np.int8, np.int64):
        assert prog.classify(np.array([[3], [4]], dtype=dtype)).tolist() == [ACCEPT, 0], dtype
    prog = compile_attempts(DetectorErrorModel(257, 1, 0, [ErrorMechanism(0.1, [{0: 1}])]), [0])
    assert prog.classify(np.array([[0], [-1]], dtype=np.int8)).tolist() == [ACCEPT, 0]
    assert prog.classify(np.array([[257], [2 ** 64 - 2]], dtype=np.uint64)).tolist() == [ACCEPT, 0]   # -1 mod 257
    assert prog.classify(np.array([[False], [True]])).tolist() == [ACCEPT, 0]


def test_unsigned_stage_above_254_is_refused():
    from sdim.dem import DetectorErrorModel, ErrorMechanism
    dem = DetectorErrorModel(3, 1, 0, [ErrorMechanism(0.1, [{0: 1}])])
    for stage in (np.array([2 ** 64 - 1], dtype=np.uint64), np.array([255], dtype=np.uint8)):
        with pytest.raises(AttemptRefusal, match="ATTEMPT_STAGE_MAP"):
            compile_attempts(dem, stage)


def test_bound_never_exceeds_one_or_the_exact_acceptance():
    """A table whose float total rounds below the sum of its rows: h stays <= 1 and the float bound rounds down."""
    from sdim.stim_io import from_stim
    c = from_stim("PAULI_CHANNEL_1(0.1,0.6,0) 1\n" * 4 + "M 0 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n")
    prog = compile_attempts(c, [0])
    assert all(h <= 1 for h in prog.harmless)
    assert prog.accept_lower_bound <= 1.0 and Fraction(prog.accept_lower_bound) <= math.prod(prog.harmless)
    for d in (3, 5):
        c, law = _small_law(d, False)
        prog = compile_attempts(c, [0, 1])
        assert Fraction(prog.accept_lower_bound) <= math.prod(prog.harmless)


@pytest.mark.parametrize("d", [2, 3])
def test_magic_only_clifford_gates_go_to_sdim_magic(d):
    """SPP is a Clifford gate that sdim.dem refuses: the program samples it with sdim.magic."""
    c = Circuit(1, d)
    c.add_gate("SPP", "Z0")
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    prog = compile_attempts(c, [0])
    assert prog.backend == "magic"
    assert sample_until_accept(prog, 10, seed=1).attempts.tolist() == [1] * 10
