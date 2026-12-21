"""
Tests of the chain form of section 15 of sdim/tableau/MAGIC.md, with the reference code of
tests/_magic_chains.py.

The chain form computes the law of a fault set from rows whose size does not grow with the number
of rounds of T gates on one qudit: chain rows (differences of consecutive axes of a qudit), runs of
equal axes, pieces of constant total and a change of gauge coordinates at private columns. These
tests check it against the dense statevector tests/_statevector.py at q = 3, 5, 7 on circuits with
several rounds of T and T_INV on one qudit and faults between paired gates, against the per-axis law
of `sdim.magic` on the circuits of the other tests at small and large q, and check that its size is
linear in the rounds.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

import sdim
from sdim import magic
from sdim.magic import MagicDetectorErrorModel

from . import _magic_chains as chains
from . import _magic_reference as ref
from . import _statevector as sv
from .test_magic_analysis import fixed_circuits
from .test_magic_model import noisy, points, unit_rows

SMALL = (3, 5, 7)
LARGE = (65537, 1000003, 2147483629)


def verification(d, rounds, gates=1, extra=(), noise=True):
    """
    A qudit magic state checked `rounds` times, with an N1 after every gate.

    Each check is `gates` T_INV on the data, CNOT from a fresh ancilla in |+>, `gates` T, M_X of
    the ancilla and RESET. The T that ends check r and the T_INV that starts check r + 1 have
    equal axes, and the noise after the T falls between them. `extra` lists gates put on the data
    right after each check's T gates, before the next T_INV (Z-preserving gates keep the run).
    Detector r compares checks r and r - 1, and the observable reads the data after an ideal
    T_INV and M_X.
    """
    c = sdim.Circuit(2, d)

    def op(name, *qudits):
        c.add_gate(name, *qudits)
        if noise:
            for q in qudits:
                c.add_gate("N1", q, prob=0.01)

    op("H", 0)
    for _ in range(gates):
        op("T", 0)
    for r in range(rounds):
        op("H", 1)
        for _ in range(gates):
            op("T_INV", 0)
        op("CNOT", 1, 0)
        for _ in range(gates):
            op("T", 0)
        for name in extra:
            op(name, 0)
        op("M_X", 1)
        op("RESET", 1)
        c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]" if r else "rec[-1]")
    for _ in range(gates):
        c.add_gate("T_INV", 0)
    c.add_gate("M_X", 0)
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


class _Law:
    def __init__(self, law):
        self.offset, self.basis = law


def pauli_faults(model, rows, gate, pauli):
    """The rows and coefficients of the Pauli ((qudit, x, z), ...) right after noise gate `gate`."""
    out = []
    for q, x, z in pauli:
        for kind, c in ((0, x), (1, z)):
            r = rows.get((gate, q, kind))
            if r is not None and c:
                out.append((r, c))
    return out


def oracle(circuit, model, faults):
    """The support of the statevector law with the Paulis [(gate, ((qudit, x, z), ...))] forced."""
    forced = sorted((sv.Fault(int(model.noise_instruction[g]), q, x, z) for g, pauli in faults for q, x, z in pauli),
                    key=lambda fault: fault.after)
    support, flat = ref.law_support(sv.detector_law(circuit, forced, with_noise=False, reference="zero"))
    assert flat, faults
    return support


def oracle_cases(d):
    rounds = 3 if d == 3 else 2
    return [verification(d, rounds), verification(d, 2, gates=2), verification(d, 2, extra=("Z", "P", "P_INV")),
            verification(d, rounds, extra=("Z",))]


@pytest.mark.parametrize("d", SMALL)
def test_chain_form_law_matches_the_statevector(d):
    """
    Every Pauli at every noise place, and random sets of two and three, on circuits with rounds of
    T and T_INV on one qudit: the law of the chain form is the statevector law.
    """
    rng = np.random.default_rng(d)
    for circuit in oracle_cases(d):
        model = magic.model(circuit, merge=False)
        form = chains.from_model(model, circuit)
        rows = unit_rows(model)
        assert len(form.runs) < model.analysis.num_axes
        places = [(g, int(model.noise_qudits[g, 0])) for g in range(len(model.noise_instruction))]
        between = 0
        for g, q in places:
            for x, z in itertools.product(range(d), repeat=2):
                if not (x or z):
                    continue
                pauli = ((q, x, z),)
                law = form.law(pauli_faults(model, rows, g, pauli))
                assert points(model, _Law(law)) == oracle(circuit, model, [(g, pauli)]), (g, pauli)
                between += bool(form.chain_totals(pauli_faults(model, rows, g, pauli))[1])
        assert between > 0
        for size in (2, 3):
            for _ in range(12):
                picks = rng.choice(len(places), size=size, replace=False)
                faults = []
                for i in picks.tolist():
                    g, q = places[i]
                    x, z = (int(v) for v in rng.integers(d, size=2))
                    faults.append((g, ((q, x or 1, z),)))
                chosen = [f for g, pauli in faults for f in pauli_faults(model, rows, g, pauli)]
                assert points(model, _Law(form.law(chosen))) == oracle(circuit, model, faults), faults


@pytest.mark.parametrize("d", SMALL)
def test_sampling_formula_in_the_new_coordinates(d):
    """Equation (6.4) on the terms of the chain form, with the coins in the new coordinates, over every coin value."""
    rng = np.random.default_rng(10 + d)
    for circuit in oracle_cases(d)[:2]:
        model = magic.model(circuit, merge=False)
        form = chains.from_model(model, circuit)
        for _ in range(20):
            faults = [(int(r), int(rng.integers(1, d))) for r in rng.choice(model.num_rows, size=3, replace=False)]
            offset, basis = form.law(faults)
            columns = sorted({k for g, _, _ in form.terms(form.chain_totals(faults)[1]) for k in form.kappa_new[g]})
            counts: dict = {}
            for values in itertools.product(range(d), repeat=len(columns)):
                x = form.sample(faults, dict(zip(columns, values)))
                key = tuple(x.get(j, 0) for j in range(form.n))
                counts[key] = counts.get(key, 0) + 1
            span = ref.span_points([[row.get(j, 0) for j in range(form.n)] for row in basis], d, form.n)
            expect = {tuple((offset.get(j, 0) + c[j]) % d for j in range(form.n)) for c in span}
            assert set(counts) == expect
            assert len(set(counts.values())) == 1


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_chain_form_law_matches_the_per_axis_law(d):
    """On the circuits of the other tests, with noise at every place, the two forms give equal laws."""
    rng = np.random.default_rng(d % 1000)
    for circ in fixed_circuits(d):
        circuit, _ = noisy(circ, everywhere=True)
        try:
            model = magic.model(circuit, merge=False)
        except magic.MagicCircuitError:
            continue
        form = chains.from_model(model, circuit)
        for r in range(model.num_rows):
            c = int(rng.integers(1, d))
            assert form.law([(r, c)]) == _per_axis(model, [(r, c)]), circ.name
        for _ in range(30):
            faults = [(int(r), int(rng.integers(1, d))) for r in rng.choice(model.num_rows, size=min(4, model.num_rows),
                                                                             replace=False)]
            assert form.law(faults) == _per_axis(model, faults), circ.name


def _per_axis(model, faults):
    """The law of unit-fault rows [(row, coefficient)] by the per-axis formulas (6.1), (6.2)."""
    d = model.dimension
    F, T = {}, {}
    for r, c in faults:
        for source, target in ((model.f(r), F), (model.tau(r), T)):
            for k, v in source.items():
                y = (target.get(k, 0) + c * v) % d
                if y:
                    target[k] = y
                else:
                    target.pop(k, None)
    law = model.analysis.law(F, T)
    return law.offset, law.basis


@pytest.mark.parametrize("d", (3, 2147483629))
def test_chain_form_is_linear_in_rounds(d):
    """The chain rows, the new gauge rows and the terms of one fault do not grow with the rounds."""
    sizes = {}
    for rounds in (8, 16, 32):
        circuit = verification(d, rounds)
        model = magic.model(circuit, merge=False)
        form = chains.from_model(model, circuit)
        sizes[rounds] = form.sizes()
        per_axis = sum(len(model.tau(r)) for r in range(model.num_rows))
        assert per_axis > rounds * rounds // 2
        assert all(len(form.terms(form.chain_totals([(r, 1)])[1])) <= 2 for r in range(model.num_rows))
        assert max(map(len, form.kappa_new)) == 1
    for key in ("rho", "kappa_chain", "kappa_new"):
        assert sizes[32][key] <= 2 * sizes[16][key] + 4 and sizes[16][key] <= 2 * sizes[8][key] + 4, (key, sizes)


@pytest.mark.parametrize("d", SMALL)
def test_merging_gates_does_not_relax_the_commutation_test(d):
    """
    T; H; T; T_INV on one qudit, undone by H_INV; T_INV; H_INV: the last two gates multiply to the
    identity, but a fault between them rotates their axis, which does not commute with the axis of
    the first gate, and its law is not uniform on a coset. sdim.magic merges the two gates only
    when no noise gate sits between them (section 17 of the note): with one there, it refuses the
    circuit.
    """
    c = sdim.Circuit(1, d)
    for name in ("H", "T", "H", "T", "T_INV", "H_INV", "T_INV", "H_INV"):
        c.add_gate(name, 0)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[0]")
    assert magic.analyze(c).reference.tolist() == [0]
    assert sv.detector_law(c, [], with_noise=False, reference="zero")[0] == pytest.approx(1.0)
    not_coset = sum(not sv.flat_on_coset(sv.detector_law(c, [sv.Fault(3, 0, x, z)], with_noise=False,
                                                         reference="zero"), d)[0]
                    for x, z in itertools.product(range(d), repeat=2) if x)
    assert not_coset > 0
    noisy = sdim.Circuit(1, d)
    for name in ("H", "T", "H", "T"):
        noisy.add_gate(name, 0)
    noisy.add_gate("N1", 0, prob=0.01)
    for name in ("T_INV", "H_INV", "T_INV", "H_INV", "M"):
        noisy.add_gate(name, 0)
    noisy.add_gate("DETECTOR", expr="rec[0]")
    with pytest.raises(magic.MagicCircuitError) as caught:
        magic.analyze(noisy)
    assert caught.value.code == "FAULT_BETWEEN_MERGED_GATES"


def long_lived_control(d, rounds):
    """
    Qudit A in T|+> and qudit B in |+>, then `rounds` times T_INV A; CNOT B A; T A, a controlled
    T X T^dag that T|+> does not see, then T_INV A and M_X of both. An N1 follows every gate.
    """
    c = sdim.Circuit(2, d)

    def op(name, *qudits):
        c.add_gate(name, *qudits)
        for q in qudits:
            c.add_gate("N1", q, prob=0.01)

    op("H", 0)
    op("H", 1)
    op("T", 0)
    for _ in range(rounds):
        op("T_INV", 0)
        op("CNOT", 1, 0)
        op("T", 0)
    c.add_gate("T_INV", 0)
    c.add_gate("M_X", 0)
    c.add_gate("M_X", 1)
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2]")
    return c


@pytest.mark.parametrize("d", (3, 2147483629))
def test_chain_rows_stay_quadratic_for_a_long_lived_control(d):
    """
    Consecutive axes of A differ by a Z on B, which lives back to the start of B, so the chain
    rows of the X faults on B grow with the rounds after them: the chain form stays quadratic
    there, smaller than the per-axis form, and exact.
    """
    rng = np.random.default_rng(5)
    sizes = {}
    for rounds in (8, 16, 32):
        circuit = long_lived_control(d, rounds)
        model = magic.model(circuit, merge=False)
        form = chains.from_model(model, circuit)
        per_axis = sum(len(model.tau(r)) for r in range(model.num_rows))
        sizes[rounds] = form.sizes()["rho"]
        assert sizes[rounds] < per_axis
        for _ in range(20):
            faults = [(int(r), int(rng.integers(1, d))) for r in rng.choice(model.num_rows, size=3, replace=False)]
            assert form.law(faults) == _per_axis(model, faults)
    assert sizes[16] > 3 * sizes[8] and sizes[32] > 3 * sizes[16], sizes


# ------------------------------------------------------------------------------ sdim.magic itself
def per_axis_model(circuit, merge=True):
    """The model of `circuit` with no chain parents: every chain row is the per-axis row of section 5."""
    analysis, faults = magic._analyze(circuit, True, noise=True, chains=False)
    return magic._build_model(analysis, faults, merge)


def production_cases(d):
    out = [verification(d, 4), verification(d, 3, gates=2), verification(d, 3, extra=("Z", "P", "P_INV")),
           long_lived_control(d, 4)]
    for circ in fixed_circuits(d):
        circuit, _ = noisy(circ, everywhere=True)
        try:
            magic.analyze(circuit)
        except magic.MagicCircuitError:
            continue
        out.append(circuit)
    return out


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_stored_chain_rows_add_up_to_the_per_axis_rows(d):
    """
    The analysis and the fault table of sdim.magic in chain form give the per-axis rows of a sweep
    without chains: kappa_g, b_g, img_g, tau of every row, the noiseless values and the gauge
    columns, and the same laws, with fewer stored entries.
    """
    rng = np.random.default_rng(31 + d % 1000)
    for circuit in production_cases(d):
        chain, plain = magic.model(circuit), per_axis_model(circuit)
        a, b = chain.analysis, plain.analysis
        assert (b.axis_parent < 0).all()
        for g in range(a.num_axes):
            assert a.img(g) == b.img(g) and a.kappa(g) == b.kappa(g)
            if a.axis_parent[g] >= 0:
                assert a.axis_qudit[a.axis_parent[g]] == a.axis_qudit[g]
        for name in ("axis_phase", "reference", "gauge_instruction", "gauge_kind", "zeta_ptr", "zeta_column",
                     "zeta_value", "target_phase"):
            assert np.array_equal(getattr(a, name), getattr(b, name)), name
        assert len(a.kappa_value) <= len(b.kappa_value) * 2 and len(chain.tau_value) <= 2 * len(plain.tau_value)
        assert chain.num_rows == plain.num_rows and chain.num_gauge_shifts == plain.num_gauge_shifts
        assert np.array_equal(chain.probability, plain.probability)
        assert np.array_equal(chain.generator_ptr, plain.generator_ptr)
        for r in range(chain.num_rows):
            assert chain.f(r) == plain.f(r) and chain.tau(r) == plain.tau(r)
        for _ in range(25):
            picks = rng.choice(chain.num_mechanisms, size=min(3, chain.num_mechanisms), replace=False)
            faults = []
            for m in picks.tolist():
                table = chain.table(m)
                if table is None:
                    faults.append((m, [int(c) for c in rng.integers(d, size=len(chain.rows(m)))]))
                else:
                    faults.append((m, [int(c) for c in table.coefficients[int(rng.integers(len(table.coefficients)))]]))
            assert chain.law(faults) == plain.law(faults)
            assert chain.totals(faults) == plain.totals(faults)
            F, T = chain.totals(faults)
            assert a.law(F, T) == plain.law(faults)


@pytest.mark.parametrize("d", (2,) + SMALL + LARGE)
def test_lines_and_corrections_do_not_depend_on_the_form(d):
    """The first-order lines, their reading and the exact corrections are those of the per-axis form."""
    rng = np.random.default_rng(d % 1000)
    for circuit in production_cases(d)[:8]:
        chain, plain = magic.model(circuit).to_dem(), per_axis_model(circuit).to_dem()
        lines, plain_lines = chain.to_generator_lines(approximate=True), plain.to_generator_lines(approximate=True)
        assert [(m.probability, m.generators, m.source) for m in lines.mechanisms] == [
            (m.probability, m.generators, m.source) for m in plain_lines.mechanisms]
        assert lines.line_mechanism == plain_lines.line_mechanism and lines.approximate == plain_lines.approximate
        if not (chain.num_detectors and chain.num_observables and lines.mechanisms):
            continue
        corrector, plain_corrector = magic.compile_corrector(chain), magic.compile_corrector(plain)
        assert all(corrector.line_rows(i) == plain_corrector.line_rows(i) for i in range(len(lines.mechanisms)))
        shots = 300
        syndromes = np.where(rng.random((shots, chain.num_detectors)) < 0.2,
                             rng.integers(1, d, size=(shots, chain.num_detectors)), 0)
        ptr = np.concatenate(([0], np.cumsum(rng.integers(0, 4, size=shots))))
        line = rng.integers(len(lines.mechanisms), size=int(ptr[-1]))
        power = rng.integers(1, d, size=int(ptr[-1]))
        read, plain_read = corrector.read_lines(ptr, line, power), plain_corrector.read_lines(ptr, line, power)
        assert all(np.array_equal(x, y) for x, y in zip(read, plain_read))
        # Hypotheses of random rows, rotating ones included, one entry per row.
        rows = [sorted(set(rng.integers(chain.num_rows, size=int(k)).tolist())) for k in rng.integers(0, 4, shots)]
        drawn = magic.Hypothesis(np.concatenate(([0], np.cumsum([len(r) for r in rows]))),
                                 np.array([r for shot in rows for r in shot], dtype=np.int64),
                                 rng.integers(1, d, size=sum(map(len, rows))))
        for hypothesis in (read, drawn):
            mine, theirs = corrector.correct(syndromes, hypothesis), plain_corrector.correct(syndromes, hypothesis)
            for x, y in zip(mine, theirs):
                assert np.array_equal(np.asarray(x), np.asarray(y))


@pytest.mark.parametrize("d", SMALL)
def test_shot_law_of_the_sampler_is_the_law(d):
    """
    The per-shot code of the sampler, over every value of the coins it reads (in the coordinates of
    section 15.4), is uniform on the law of the model, for single faults and random sets.
    """
    rng = np.random.default_rng(70 + d)
    for circuit in production_cases(d)[:5]:
        model = magic.model(circuit, merge=False)
        sampler = magic.compile_sampler(model, seed=1)
        n = model.analysis.num_targets
        for _ in range(30):
            ms = rng.choice(model.num_mechanisms, size=min(int(rng.integers(1, 4)), model.num_mechanisms),
                            replace=False)
            faults = [(int(m), [int(c) for c in rng.integers(d, size=len(model.rows(int(m))))]) for m in ms]
            law = model.law(faults)
            _, columns = sampler._shot(faults)
            assert d ** len(columns) <= 5000
            seen = set()
            for values in itertools.product(range(d), repeat=len(columns)):
                x, _ = sampler._shot(faults, dict(zip(columns, values)))
                seen.add(tuple(int(v) for v in x))
            span = ref.span_points([[row.get(j, 0) for j in range(n)] for row in law.basis], d, n)
            assert seen == {tuple((law.offset.get(j, 0) + c[j]) % d for j in range(n)) for c in span}


def test_text_form_with_chain_parents():
    """
    A model with parents writes `parent=A<h>` and reads back equal, and its file says qxdem v2. A
    model without parents writes the v1 text, and the parents are checked when a model is built.
    """
    for d in (3, 2147483629):
        dem = magic.to_dem(verification(d, 3))
        text = str(dem)
        assert "parent=A" in text and MagicDetectorErrorModel.from_text(text) == dem
        assert (dem.axis_parent >= 0).sum() == dem.num_axes - 1
        plain = per_axis_model(verification(d, 3)).to_dem()
        assert "parent=" not in str(plain) and MagicDetectorErrorModel.from_text(str(plain)) == plain
        assert [dem.kappa(g) for g in range(dem.num_axes)] == [plain.kappa(g) for g in range(plain.num_axes)]
        assert [dem.tau(r) for r in range(dem.num_rows)] == [plain.tau(r) for r in range(plain.num_rows)]
    bad = text.replace("parent=A0", "parent=A5", 1)
    with pytest.raises(ValueError, match="earlier axis"):
        MagicDetectorErrorModel.from_text(bad)
    parts = {f.name: getattr(dem, f.name) for f in dem.__dataclass_fields__.values()}
    twice = dem.axis_parent.copy()
    twice[2] = twice[1]
    with pytest.raises(ValueError, match="parent of two axes"):
        MagicDetectorErrorModel(**{**parts, "axis_parent": twice})
    with pytest.raises(ValueError, match="earlier axis"):
        MagicDetectorErrorModel(**{**parts, "axis_parent": np.arange(dem.num_axes)})


def test_text_file_header_names_the_version(tmp_path):
    """write_to_file says qxdem v2 for a model with parents and v1 for one without, and both read back."""
    dem = magic.to_dem(verification(5, 2))
    plain = per_axis_model(verification(5, 2)).to_dem()
    for model, version in ((dem, "v2"), (plain, "v1")):
        path = tmp_path / f"{version}.qxdem"
        model.write_to_file(path)
        assert path.read_text().splitlines()[0].endswith(f"(format: qxdem {version})")
        assert MagicDetectorErrorModel.read_from_file(path) == model


@pytest.mark.parametrize("d", (3, 2147483629))
def test_model_and_sampler_are_linear_in_rounds(d):
    """
    The stored rows of the verification circuit grow linearly in the rounds, a fault rotates at
    most one run, and the sampler reads at most one gauge coin per term.
    """
    sizes = {}
    for rounds in (64, 128, 256):
        model = magic.model(verification(d, rounds))
        sampler = magic.compile_sampler(model, seed=1)
        an = model.analysis
        sizes[rounds] = len(model.tau_value) + len(an.kappa_value)
        assert np.diff(model.tau_ptr).max() <= 1 and np.diff(an.kappa_ptr).max() <= 1
        chain = sampler._arrays.axes[2:-1]
        assert np.diff(chain[12]).max() <= 1          # every row kappa' has at most one entry
        det, obs = sampler.sample(2000)
        assert det.shape == (2000, rounds)
    assert sizes[256] <= 2 * sizes[128] + 8 and sizes[128] <= 2 * sizes[64] + 8, sizes


# sha256 (first 16 hex digits) of seeded samples of the verification circuit with 3 rounds, 1000
# shots from seed 7 in two calls (300 and 700), in the chain form of section 15.
_SAMPLE_DIGESTS = {3: "a250729c9068e5c4", 5: "0676d790057b5ac7", 7: "22cb30ae271e10eb", 65537: "c51f02b77b015c73",
                   1000003: "39bbc37bb54bdc16", 2147483629: "00a799eddf64f5be"}


def _sample_digest(d):
    import hashlib
    sampler = magic.compile_sampler(verification(d, 3), seed=7)
    h = hashlib.sha256()
    for shots in (300, 700):
        det, obs = sampler.sample(shots)
        h.update(det.astype("<i8").tobytes())
        h.update(obs.astype("<i8").tobytes())
    return h.hexdigest()[:16]


@pytest.mark.parametrize("d", sorted(_SAMPLE_DIGESTS))
def test_seeded_samples_of_the_chain_form_are_frozen(d):
    """A fixed seed gives these samples. The digest changes only with the stream of the sampler."""
    assert _sample_digest(d) == _SAMPLE_DIGESTS[d]


def test_cancelled_runs_need_no_per_axis_workspace():
    import tracemalloc

    if tracemalloc.is_tracing():
        pytest.skip("needs an isolated allocation trace")
    # Each adjacent T and T_INV pair has opposite signs on the same axis.
    n = 4096
    sign = np.tile(np.array([1, -1], dtype=np.int64), n // 2)
    parent = np.arange(n, dtype=np.int64) - 1
    parent[::2] = -1
    ptr = np.arange(n + 1, dtype=np.int64)
    phase = np.zeros(n, dtype=np.int64)
    kappa = ((ptr + 1) // 2, np.arange(n // 2, dtype=np.int64), np.ones(n // 2, dtype=np.int64))
    ch = magic._build_chains(2, sign, phase, ptr, phase, np.ones_like(phase), *kappa, parent, n // 2)
    assert len(ch.run_start) == n // 2 and not len(ch.net_runs)
    tracemalloc.start()
    try:
        rows = magic._net_run_kappas(2, ch, *kappa, n // 2)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert [a.tolist() for a in rows] == [[0], [], []]
    assert peak < 64 * 1024


def cancelling_chain(d, m, rounds):
    """
    Qudit 0 picks up a gauge row with m entries from m qudits in T|+>, then `rounds` times the
    gates T, X, T_INV, X_INV, T_INV, X, T, X_INV, whose X gates split it into runs of one gate.
    The chain row of the first gate has a private column and a long row, and the later rows
    cancel most of it, so restarting the gauge rows there would make every later row long.
    """
    c = sdim.Circuit(m + 2, d)
    c.add_gate("H", 1)
    for i in range(m):
        c.add_gate("H", 2 + i)
        c.add_gate("T", 2 + i)
    c.add_gate("CNOT", 1, 0)
    for i in range(m):
        c.add_gate("CNOT", 2 + i, 0)
    c.add_gate("T", 0)
    c.add_gate("T_INV", 0)
    for i in range(m):
        c.add_gate("CNOT_INV", 2 + i, 0)
    for _ in range(rounds):
        for name in ("T", "X", "T_INV", "X_INV", "T_INV", "X", "T", "X_INV"):
            c.add_gate(name, 0)
            if name == "T_INV":
                c.add_gate("N1", 0, prob=0.01)
    c.add_gate("N1", 0, prob=0.01)
    c.add_gate("N1", 1, prob=0.01)
    c.add_gate("M_X", 0)
    c.add_gate("M_X", 1)
    c.add_gate("DETECTOR", expr="rec[0] + rec[1]")
    return c


@pytest.mark.parametrize("d", (3, 5, 2147483629))
def test_gauge_rows_of_the_runs_are_never_longer_than_per_axis(d):
    """
    The rows kappa' of the runs have at most one entry per run more than the rows kappa_g, also
    on a chain where restarting at every private column (section 15.4) would make them grow
    quadratically, and the law stays that of the per-axis form.
    """
    rng = np.random.default_rng(3)
    for m in (8, 16, 32):
        circuit = cancelling_chain(d, m, m)
        model = magic.model(circuit)
        an = model.analysis
        ch = magic._chains_of(an)
        assert len(ch.kap_col) <= sum(len(an.kappa(g)) + 1 for g in ch.run_axis.tolist())
        plain = per_axis_model(circuit)
        for _ in range(20):
            faults = [(int(r), [int(c) for c in rng.integers(d, size=len(model.rows(int(r))))])
                      for r in rng.choice(model.num_mechanisms, size=min(3, model.num_mechanisms), replace=False)]
            assert model.law(faults) == plain.law(faults)
    for circuit in production_cases(d):
        an = magic.model(circuit).analysis
        ch = magic._chains_of(an)
        assert len(ch.kap_col) <= sum(len(an.kappa(g)) + 1 for g in ch.run_axis.tolist())


def long_restart(d, m):
    """
    The circuit of the review: the first T on qudit 0 has a private column (the start of qudit 1)
    and m columns of the qudits in T|+>, and the last run's row kappa_g is one entry.
    """
    c = sdim.Circuit(m + 2, d)
    c.add_gate("H", 1)
    for i in range(m):
        c.add_gate("H", 2 + i)
        c.add_gate("T", 2 + i)
    c.add_gate("CNOT", 1, 0)
    for i in range(m):
        c.add_gate("CNOT", 2 + i, 0)
    c.add_gate("T", 0)
    c.add_gate("T_INV", 0)
    for i in range(m):
        c.add_gate("CNOT_INV", 2 + i, 0)
    c.add_gate("T_INV", 0)
    c.add_gate("N1", 0, prob=0.5, noise_channel="f")
    c.add_gate("T", 0)
    c.add_gate("M_X", 0)
    c.add_gate("M_X", 1)
    c.add_gate("DETECTOR", expr="rec[0] + rec[1]")
    return c


@pytest.mark.parametrize("d", (3, 5, 2147483629))
def test_each_gauge_row_is_at_most_one_entry_longer_than_per_axis(d):
    """
    Every row kappa' of a run has at most one entry more than kappa_g of the run's axes, so a
    rotating fault never reads a row that grows with the circuit where the per-axis form reads one
    entry.
    """
    for circuit in [long_restart(d, m) for m in (4, 16, 64)] + [cancelling_chain(d, 8, 8)] + production_cases(d):
        an = magic.model(circuit).analysis
        ch = magic._chains_of(an)
        lengths = np.diff(ch.kap_ptr)
        for r, g in enumerate(ch.run_axis.tolist()):
            assert lengths[r] <= len(an.kappa(g)) + 1


def checks_after_a_long_prefix(d, rounds, m=2):
    """
    Qudit 0 first gets a chain row with a private column and m more columns, through T, T_INV and
    CNOTs from qudits in T|+>, then `rounds` checks of T X T^dag as in `verification`, with an N1
    after every gate. Restarting at the first private column breaks the bound of the runs right
    after it, and restarting at each check keeps every row short.
    """
    q, p, anc = 0, 1, 2 + m
    c = sdim.Circuit(3 + m, d)

    def op(name, *qudits):
        c.add_gate(name, *qudits)
        for x in qudits:
            c.add_gate("N1", x, prob=0.001)

    op("H", p)
    for i in range(m):
        op("H", 2 + i)
        op("T", 2 + i)
    op("CNOT", p, q)
    for i in range(m):
        op("CNOT", 2 + i, q)
    op("T", q)
    op("T_INV", q)
    for i in range(m):
        op("CNOT_INV", 2 + i, q)
    for r in range(rounds):
        op("H", anc)
        op("T_INV", q)
        op("CNOT", anc, q)
        op("T", q)
        op("M_X", anc)
        op("RESET", anc)
        if r:
            c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    c.add_gate("M_X", q)
    c.add_gate("M_X", p)
    return c


@pytest.mark.parametrize("d", (3, 2147483629))
def test_restarts_are_chosen_per_segment(d):
    """
    A run near the start of a chain that a restart would make long does not stop the restarts of
    the checks after it: the rows kappa' stay linear in the rounds, and the law is the per-axis law.
    """
    rng = np.random.default_rng(9)
    sizes = {}
    for rounds in (16, 32, 64):
        circuit = checks_after_a_long_prefix(d, rounds)
        model = magic.model(circuit)
        ch = magic._chains_of(model.analysis)
        sizes[rounds] = len(ch.kap_col)
        assert np.diff(ch.kap_ptr).max() <= 3
        plain = per_axis_model(circuit)
        for _ in range(10):
            faults = [(int(m), [int(c) for c in rng.integers(d, size=len(model.rows(int(m))))])
                      for m in rng.choice(model.num_mechanisms, size=3, replace=False)]
            assert model.law(faults) == plain.law(faults)
    assert sizes[64] <= 2 * sizes[32] + 8 and sizes[32] <= 2 * sizes[16] + 8, sizes


def test_runs_with_an_empty_img_do_not_force_an_undo():
    """
    The choice of restarts of section 15.4 on one chain of three runs. Run 0 has the private
    column 0 and three shared columns, run 1 the private column 1, and run 2 has no private
    column and cancels the shared columns of run 0, so kappa_2 = {0, 1}. Both choices at run 1
    give run 2 a row with 4 or 5 entries, beyond the bound 3. When run 2 is live this undoes the
    restart at run 0. When its row img is empty it is never a term, so it takes no part in the
    choice, and both restarts stay.
    """
    d = 5
    rows = {0: {0: 1, 20: 1, 21: 1, 22: 1}, 1: {1: 1}, 2: {20: d - 1, 21: d - 1, 22: d - 1}}
    private = [0, 1, -1]

    def add_chain_row(acc, g):
        for k, v in rows[g].items():
            y = (acc.get(k, 0) + v) % d
            if y:
                acc[k] = y
            else:
                acc.pop(k, None)

    assert magic._restarts([0, 1, 2], private, add_chain_row, [1, 1, 1]) == [False, False, False]
    assert magic._restarts([0, 1, 2], private, add_chain_row, [1, 1, 0]) == [True, True, False]
