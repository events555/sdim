"""
Tests of `sdim.magic.model`: the fault table and the mechanisms of noisy Clifford+T circuits.

Four independent references are used:

- `DetectorErrorModel.from_circuit` on circuits without T gates, where the model must hold the
  same mechanisms, at small and at large d;
- the dense statevector oracle tests/_statevector.py at d = 3, 5, 7, with a fault forced at the
  place of a noise gate, for every unit fault, for faults with other coefficients, for the rows
  of table channels and for random fault sets;
- the sparse reference tests/_magic_sparse.py, which has no cost in d, at large d;
- closed forms of single-fault laws at large d.
"""
from __future__ import annotations

import time

import numpy as np
import pytest

import sdim
from sdim import magic
from sdim.dem import DetectorErrorModel, ErrorMechanism

from . import _magic_circuits as circuits
from . import _magic_reference as ref
from . import _magic_sparse as sparse
from . import _statevector as sv
from .test_magic_analysis import as_sparse, memory_circuit, random_circuit

SMALL = (3, 5, 7)
LARGE = (65537, 1000003, 2147483629)


# ------------------------------------------------------------------------------ helpers
def random_pauli(rng, d, coords):
    """A non-identity Pauli as a tuple of `coords` exponents."""
    while True:
        key = tuple(int(v) for v in rng.integers(d, size=coords))
        if any(key):
            return key


def add_noise(out, rng, d, n, kinds):
    """Adds one random noise gate of one of the given kinds."""
    kind = str(rng.choice(kinds))
    q = int(rng.integers(n))
    p = float(rng.uniform(0.01, 0.2))
    if kind in "dfp":
        out.add_gate("N1", q, prob=p, noise_channel=kind)
    elif kind == "t1":
        out.add_gate("N1", q, pauli_probs={random_pauli(rng, d, 2): p / 2 for _ in range(int(rng.integers(1, 4)))})
    elif n > 1:
        q2 = int((q + 1 + rng.integers(n - 1)) % n)
        if kind == "d2":
            out.add_gate("N2", q, q2, prob=p)
        else:
            out.add_gate("N2", q, q2, pauli_probs={random_pauli(rng, d, 4): p / 2
                                                   for _ in range(int(rng.integers(1, 4)))})


def noisy(circ, rng=None, kinds=("d", "f", "p", "t1", "d2", "t2"), everywhere=False):
    """
    The sdim circuit of a test circuit with noise gates.

    With `everywhere`, an N1 with channel 'd' follows every op on every qudit, and comes before
    the first op, so the unit faults of the model are the X and Z faults at every place. With a
    generator, one or two random gates of `kinds` are added at each place with probability 1/2.

    Returns:
        tuple: (circuit, place of each noise gate), where the place is the index of the op of the
            test circuit that the gate follows, -1 before the first op.
    """
    d, n = circ.d, circ.n
    out = sdim.Circuit(n, d)
    place = []

    def site(after):
        before = len(out.operations)
        if everywhere:
            out.add_gate("N1", list(range(n)), prob=0.01)
        if rng is not None and rng.random() < 0.5:
            for _ in range(int(rng.integers(1, 3))):
                add_noise(out, rng, d, n, kinds)
        place.extend([after] * (len(out.operations) - before))

    site(-1)
    for i, op in enumerate(circ.ops):
        if op[0] == "MUL":
            out.add_gate("MUL", op[1], a=op[2])
        else:
            out.add_gate(op[0], *op[1:])
        site(i)
    for det in circ.detectors:
        out.add_gate("DETECTOR", expr=" + ".join(f"{c % d}*rec[{r}]" for r, c in det.items()))
    return out, place


def as_dem(model) -> DetectorErrorModel:
    """The detector error model that a model without T gates holds."""
    an = model.analysis
    assert len(model.tau_axis) == 0
    mechanisms = [ErrorMechanism(float(model.probability[m]), [model.f(r) for r in model.rows(m)], model.source(m),
                                 model.table(m)) for m in range(model.num_mechanisms)]
    return DetectorErrorModel(an.dimension, an.num_detectors, an.num_observables, mechanisms,
                              an.detector_labels, an.observable_labels)


def unit_rows(model) -> dict:
    """{(noise gate, qudit, kind): row} of a model that was built without merging."""
    assert not model.merged
    return {(int(g), int(q), int(k)): r
            for r, (g, q, k) in enumerate(zip(model.fault_gate, model.fault_qudit, model.fault_kind))}


def fault_totals(model, rows, gate, pauli):
    """
    (F, T) of the Pauli `pauli` = ((qudit, x, z), ...) right after noise gate `gate`. A unit
    fault without a row, which the model left out as a gauge shift or as invisible, adds nothing.
    """
    d = model.dimension
    F, T = {}, {}
    for q, x, z in pauli:
        for kind, c in ((0, x), (1, z)):
            r = rows.get((gate, q, kind))
            if r is not None and c:
                sparse.dict_add(F, model.f(r), c, d)
                sparse.dict_add(T, model.tau(r), c, d)
    return F, T


def points(model, law) -> set:
    """The support of a law as absolute outcomes."""
    an = model.analysis
    d, n = an.dimension, an.num_targets
    base = [(int(an.reference[j]) + law.offset.get(j, 0)) % d for j in range(n)]
    span = ref.span_points([[row.get(j, 0) for j in range(n)] for row in law.basis], d, n)
    return {tuple(int((a + b) % d) for a, b in zip(base, c)) for c in span}


def oracle_points(circuit, model, faults) -> set:
    """The support of the statevector law with the Paulis `faults` = [(gate, pauli)] forced."""
    forced = [sv.Fault(int(model.noise_instruction[gate]), q, x, z) for gate, pauli in faults for q, x, z in pauli]
    forced.sort(key=lambda fault: fault.after)
    support, flat = ref.law_support(sv.detector_law(circuit, forced, with_noise=False, reference="zero"))
    assert flat, faults
    return support


def oracle_circuits(d):
    """Small accepted circuits: T gates, mid-circuit M and M_X, reuse with and without RESET."""
    return [circuits.worked_example(d), circuits.reset_reuse(d), circuits.measure_reuse(d, 1),
            circuits.measure_reuse(d, 2), circuits.phase_axis(d), circuits.hidden(d)]


def gate_paulis(circuit, model, gate, rng, d):
    """A random Pauli that noise gate `gate` can apply, as ((qudit, x, z), ...)."""
    code = int(model.noise_code[gate])
    q0, q1 = (int(q) for q in model.noise_qudits[gate])
    if code == 1:
        return ((q0, int(rng.integers(1, d)), 0),)
    if code == 2:
        return ((q0, 0, int(rng.integers(1, d))),)
    if code >= 4:
        # A table channel applies the Paulis of its table only. A gate whose Paulis are all
        # unseen has no mechanism and no rows.
        keys = list(circuit.operations[int(model.noise_instruction[gate])].params["pauli_probs"])
        key = keys[int(rng.integers(len(keys)))]
    else:
        key = random_pauli(rng, d, 4 if code == 3 else 2)
    return ((q0, key[0], key[1]),) + (((q1, key[2], key[3]),) if len(key) == 4 else ())


# ------------------------------------------------------------------------------ circuits without T gates
@pytest.mark.parametrize("d", SMALL + LARGE)
@pytest.mark.parametrize("merge", (True, False))
def test_t_free_model_is_the_detector_error_model(d, merge):
    """Without T gates the model holds the mechanisms of sdim.dem, entry for entry and name for name."""
    seen = {True: 0, False: 0}
    for seed in range(300):
        rng = np.random.default_rng(7000 + seed)
        circ = random_circuit(d, 1000 + seed, magic_gates=False)
        if not circ.detectors:
            continue
        circuit, _ = noisy(circ, rng)
        try:
            dem = DetectorErrorModel.from_circuit(circuit, merge=merge)
        except ValueError as error:
            with pytest.raises(ValueError) as caught:
                magic.model(circuit, merge=merge)
            assert "not deterministic" in str(error) and caught.value.code == "NONDETERMINISTIC_DETECTOR"
            seen[False] += 1
            continue
        model = magic.model(circuit, merge=merge)
        assert model.num_gauge_shifts == 0 and model.merged == merge
        mine = as_dem(model)
        assert mine == dem, circ.name
        assert str(mine) == str(dem)
        seen[True] += 1
    assert seen[True] >= 15 and seen[False] >= 15, seen


@pytest.mark.parametrize("d", (3, 2147483629))
def test_t_free_memory_circuit_is_the_detector_error_model(d):
    """The same on a repetition memory with circuit-level noise, where many lines merge."""
    circuit = noisy_memory(d, 5, 4, magic_layer=False)
    for merge in (True, False):
        dem = DetectorErrorModel.from_circuit(circuit, merge=merge)
        model = magic.model(circuit, merge=merge)
        assert as_dem(model) == dem and str(as_dem(model)) == str(dem)
        assert len(dem.mechanisms) > 30
    assert magic.model(circuit).num_mechanisms < magic.model(circuit, merge=False).num_mechanisms


def test_noise_errors_are_those_of_sdim_dem():
    """A bad noise gate is refused with the message of sdim.dem."""
    def build(change):
        circuit = sdim.Circuit(2, 5)
        circuit.add_gate("H", 0)
        circuit.add_gate("T", 0)
        circuit.add_gate("T_INV", 0)
        change(circuit)
        circuit.add_gate("H_INV", 0)
        circuit.add_gate("M", [0, 1])
        circuit.add_gate("DETECTOR", expr="rec[-2]")
        return circuit

    def messages(change):
        out = []
        for call, strip in ((magic.model, False), (DetectorErrorModel.from_circuit, True)):
            circuit = build(change)
            if strip:
                circuit.operations = [i for i in circuit.operations if i.name not in ("T", "T_INV")]
            with pytest.raises((ValueError, KeyError)) as caught:
                call(circuit)
            out.append((type(caught.value), str(caught.value)))
        return out

    changes = [
        lambda c: (c.add_gate("N1", 0, prob=0.1), c.operations[-1].params.update(noise_channel="q")),
        lambda c: c.add_gate("N1", 0, prob=0.99),
        lambda c: c.add_gate("N2", 0, 1, prob=0.99999),
        lambda c: (c.add_gate("N1", 0, pauli_probs={(1, 0): 0.1}), c.operations[-1].params.update(prob=0.1)),
        lambda c: (c.add_gate("N1", 0, pauli_probs={(1, 0): 0.1}),
                   c.operations[-1].params["pauli_probs"].update({(0, 0): 0.2})),
        lambda c: (c.add_gate("N2", 0, 1, prob=0.1), c.operations[-1].params.update(prob_dist=[0.5, 0.5])),
        lambda c: (c.add_gate("N1", 0, prob=0.1), c.operations[-1].params.update(prob="x")),
        lambda c: (c.add_gate("N1", 0, prob=0.1), c.operations[-1].params.pop("prob")),
    ]
    for change in changes:
        mine, theirs = messages(change)
        # The gate names carry the IR index, which counts the two T gates of the magic circuit.
        assert mine[0] is theirs[0]
        assert mine[1].replace("@3:", "@1:") == theirs[1], (mine, theirs)
    # The random state of the caller is kept.
    state = np.random.get_state()[1].copy()
    magic.model(build(lambda c: c.add_gate("N1", 0, prob=0.1)))
    assert (np.random.get_state()[1] == state).all()


# ------------------------------------------------------------------------------ the statevector oracle
@pytest.mark.parametrize("d", SMALL)
def test_every_unit_fault_has_the_statevector_law(d):
    """
    An X and a Z noise place after every op on every qudit. The law (6.1), (6.2) at the rows of
    every unit fault equals the statevector law with that fault forced. This covers faults next
    to T gates, before M and M_X, on measured qudits that are used again, and after RESET, and
    it covers the unit faults that the model leaves out as gauge shifts: their law must be the
    noiseless one.
    """
    coins = shifts = 0
    for circ in oracle_circuits(d):
        circuit, _ = noisy(circ, everywhere=True)
        model = magic.model(circuit, merge=False)
        rows = unit_rows(model)
        an = model.analysis
        noiseless = {tuple(an.reference.tolist())}
        for gate in range(len(model.noise_code)):
            q = int(model.noise_qudits[gate, 0])
            for kind in (0, 1):
                pauli = ((q, 1 - kind, kind),)
                law = an.law(*fault_totals(model, rows, gate, pauli))
                expect = oracle_points(circuit, model, [(gate, pauli)])
                assert points(model, law) == expect, (circ.name, gate, kind)
                if (gate, q, kind) not in rows:
                    assert expect == noiseless
                else:
                    r = rows[(gate, q, kind)]
                    # tau lists later axes only.
                    assert all(an.axis_instruction[g] > model.noise_instruction[gate] for g in model.tau(r))
                coins += len(expect) > 1
        shifts += model.num_gauge_shifts
    assert coins >= 20 and shifts >= 10


@pytest.mark.parametrize("d", SMALL)
def test_faults_of_every_channel_and_fault_sets_have_the_statevector_law(d):
    """
    Random noise gates of every channel. Single faults with any coefficients, where the
    quadratic term enters, every row of the table channels through `MagicModel.law`, and random
    sets of two to four faults through the totals.
    """
    rng = np.random.default_rng(50 + d)
    n_single, n_sets = {3: (30, 30), 5: (15, 12), 7: (6, 5)}[d]
    coins = tables = 0
    for circ in oracle_circuits(d):
        circuit, _ = noisy(circ, rng)
        model = magic.model(circuit, merge=False)
        rows = unit_rows(model)
        an = model.analysis
        n_gates = len(model.noise_code)
        if n_gates == 0:
            continue
        for _ in range(n_single):
            gate = int(rng.integers(n_gates))
            pauli = gate_paulis(circuit, model, gate, rng, d)
            law = an.law(*fault_totals(model, rows, gate, pauli))
            expect = oracle_points(circuit, model, [(gate, pauli)])
            assert points(model, law) == expect, (circ.name, gate, pauli)
            coins += len(expect) > 1
        for _ in range(n_sets):
            faults = []
            for _ in range(int(rng.integers(2, 5))):
                gate = int(rng.integers(n_gates))
                faults.append((gate, gate_paulis(circuit, model, gate, rng, d)))
            F, T = {}, {}
            for gate, pauli in faults:
                f, tau = fault_totals(model, rows, gate, pauli)
                sparse.dict_add(F, f, 1, d)
                sparse.dict_add(T, tau, 1, d)
            assert points(model, an.law(F, T)) == oracle_points(circuit, model, faults), (circ.name, faults)
        # Table mechanisms through the public methods, one alternative at a time.
        for m in range(model.num_mechanisms):
            table = model.table(m)
            if table is None:
                continue
            gate = int(model.source_gate[model.source_ptr[m]])
            q0, q1 = (int(q) for q in model.noise_qudits[gate])
            for key in table.coefficients.tolist()[:2]:
                pauli = ((q0, key[0], key[1]),) + (((q1, key[2], key[3]),) if len(key) == 4 else ())
                assert points(model, model.law([(m, key)])) == oracle_points(circuit, model, [(gate, pauli)])
                tables += 1
    assert coins >= 10 and tables >= 5


@pytest.mark.parametrize("d", SMALL)
def test_merged_model_is_the_unmerged_one_on_lines(d):
    """
    Merging changes no row up to a scalar: every merged line is the scaled row of each of its
    gates, its probability is their merged probability, and the other mechanisms are unchanged.
    """
    rng = np.random.default_rng(90 + d)
    merged_lines = 0
    for circ in oracle_circuits(d) + [circuits.shared_gauge(d), circuits.mid_measure(d)]:
        circuit, _ = noisy(circ, rng, kinds=("d", "f", "p", "d2", "t1"), everywhere=True)
        plain = magic.model(circuit, merge=False)
        merged = magic.model(circuit)
        by_gate = {int(plain.source_gate[plain.source_ptr[m]]): m for m in range(plain.num_mechanisms)}
        assert sorted(merged.source_gate.tolist()) == sorted(plain.source_gate.tolist())
        for m in range(merged.num_mechanisms):
            gates = merged.source_gate[merged.source_ptr[m]:merged.source_ptr[m + 1]].tolist()
            assert merged.source(m) == "+".join(plain.source(by_gate[g]) for g in gates)
            if len(gates) == 1 and (len(merged.rows(m)) > 1 or merged.table(m) is not None):
                k = by_gate[gates[0]]
                assert [(merged.f(r), merged.tau(r)) for r in merged.rows(m)] == [
                    (plain.f(r), plain.tau(r)) for r in plain.rows(k)]
                assert merged.probability[m] == plain.probability[k] and merged.table(m) == plain.table(k)
                continue
            (row,) = merged.rows(m)
            line = {**merged.f(row), **{("axis", g): v for g, v in merged.tau(row).items()}}
            assert next(iter(line.values())) == 1
            keep = 1.0
            for g in gates:
                (r,) = plain.rows(by_gate[g])
                other = {**plain.f(r), **{("axis", a): v for a, v in plain.tau(r).items()}}
                scale = next(iter(other.values()))
                assert other == {t: v * scale % d for t, v in line.items()}
                keep *= 1.0 - plain.probability[by_gate[g]]
            assert merged.probability[m] == pytest.approx(1.0 - keep, rel=1e-12)
            merged_lines += len(gates) > 1
    assert merged_lines >= 5


# ------------------------------------------------------------------------------ gauge shifts
def gauge_columns(an) -> list:
    """The columns of the gauge events of an analysis without compression, over targets and axes."""
    columns = [dict() for _ in range(an.num_gauge_columns)]
    for j in range(an.num_targets):
        for k, v in an.zeta(j).items():
            columns[k][j] = v
    for g in range(an.num_axes):
        for k, v in an.kappa(g).items():
            columns[k][("axis", g)] = v
    return columns


def proportional(row: dict, column: dict, d: int) -> bool:
    if not row or row.keys() != column.keys():
        return False
    t = next(iter(row))
    scale = row[t] * pow(column[t], -1, d) % d
    return all(row[k] == column[k] * scale % d for k in row)


@pytest.mark.parametrize("d", SMALL)
@pytest.mark.parametrize("compress", (True, False))
def test_gauge_shift_rule_is_exact(d, compress):
    """
    A unit fault is left out exactly when its raw row, read from the sweep without the model, is
    a non-zero multiple of the column of one gauge event of the uncompressed analysis. Every
    other non-empty row is stored unchanged.
    """
    dropped = 0
    for circ in oracle_circuits(d) + [circuits.shared_gauge(d), circuits.mid_measure(d)]:
        circuit, _ = noisy(circ, everywhere=True)
        model = magic.model(circuit, merge=False, compress=compress)
        rows = unit_rows(model)
        raw = magic.analyze(circuit, compress=False)
        columns = gauge_columns(raw)
        sweep = raw._sweep
        n_real = raw.num_targets
        gates = range(len(model.noise_code))
        probe_op = np.repeat([np.searchsorted(sweep.instruction, model.noise_instruction[g], "right") - 1
                              for g in gates], 2)
        probe_qudit = np.repeat(model.noise_qudits[:, 0], 2)
        ptr, tgt, val, _, _ = sweep.run(probe_op, probe_qudit, np.tile([0, 1], len(gates)))
        for g in gates:
            for kind in (0, 1):
                k = 2 * g + kind
                row = {(t if t < n_real else ("axis", t - n_real)): v
                       for t, v in zip(tgt[ptr[k]:ptr[k + 1]].tolist(), val[ptr[k]:ptr[k + 1]].tolist())}
                is_shift = any(proportional(row, column, d) for column in columns)
                key = (g, int(model.noise_qudits[g, 0]), kind)
                assert (key in rows) == (bool(row) and not is_shift), (circ.name, key)
                if key in rows:
                    r = rows[key]
                    assert {**model.f(r), **{("axis", a): v for a, v in model.tau(r).items()}} == row
                dropped += is_shift
        assert model.num_gauge_shifts == sum(
            1 for g in gates for kind in (0, 1)
            if (g, int(model.noise_qudits[g, 0]), kind) not in rows) - sum(
            1 for k in range(2 * len(gates)) if ptr[k] == ptr[k + 1])
    assert dropped >= 10


def grouped_gauge_shifts(cptr, ctgt, cval, row_ptr, row_tgt, row_val, d):
    """The gauge-shift rule by grouping all scaled columns and rows together (`sdim.dem._line_groups`)."""
    from sdim.dem import _line_groups, _scale_lines
    n_cols = len(cptr) - 1
    row_sizes = np.diff(row_ptr)
    rows = np.flatnonzero(row_sizes > 0)
    out = np.zeros(len(row_sizes), dtype=bool)
    if n_cols == 0 or len(rows) == 0:
        return out
    ptr = np.zeros(n_cols + len(rows) + 1, dtype=np.int64)
    np.cumsum(np.concatenate((np.diff(cptr), row_sizes[rows])), out=ptr[1:])
    scaled, _ = _scale_lines(ptr, np.concatenate((cval, row_val)), d)
    group = _line_groups(ptr, np.concatenate((ctgt, row_tgt)), scaled)
    is_gauge = np.zeros(int(group.max()) + 1, dtype=bool)
    is_gauge[group[:n_cols]] = True
    out[rows] = is_gauge[group[n_cols:]]
    return out


@pytest.mark.parametrize("d", SMALL)
@pytest.mark.parametrize("collide", (False, True))
def test_gauge_shift_lookup_matches_grouping(d, collide, monkeypatch):
    """
    The hash lookup of `_gauge_shifts` drops the same rows as grouping the columns and rows
    together. With every hash equal, each row that hits is checked against every column.
    """
    calls = []
    lookup = magic._gauge_shifts

    def recording(*args):
        out = lookup(*args)
        calls.append((args, out))
        return out

    monkeypatch.setattr(magic, "_gauge_shifts", recording)
    if collide:
        monkeypatch.setattr(magic, "_line_hashes", lambda ptr, tgt, val: np.zeros(len(ptr) - 1, dtype=np.uint64))
    circs = oracle_circuits(d)[:4] + [circuits.shared_gauge(d), circuits.mid_measure(d)]
    for circ in circs:
        circuit, _ = noisy(circ, everywhere=True)
        for compress in (True, False):
            magic.model(circuit, merge=False, compress=compress)
    magic.model(noisy_memory(d, 3, 3))
    assert len(calls) == 2 * len(circs) + 1
    dropped = 0
    for args, out in calls:
        np.testing.assert_array_equal(out, grouped_gauge_shifts(*args))
        dropped += int(out.sum())
    assert dropped > 0


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_faults_that_a_measurement_cannot_see_are_left_out(d):
    """
    A qudit is measured and used again, and the later T gates have axes X_0 at the measurement.
    A Z fault right before the M (or X before the M_X) then has a non-empty row, the gauge
    column of that record, and the model has no mechanism for it. The other fault there is kept.
    """
    for basis, unseen, seen in (("M", "p", "f"), ("M_X", "f", "p")):
        circuit = sdim.Circuit(1, d)
        # After an M the qudit is turned so that the axes of the T gates are X_0 at the M.
        turn, back = (["H"], ["H_INV"]) if basis == "M" else ([], [])
        for name in (["H"] if basis == "M_X" else []):
            circuit.add_gate(name, 0)
        circuit.add_gate("N1", 0, prob=0.01, noise_channel=unseen)
        circuit.add_gate("N1", 0, prob=0.02, noise_channel=seen)
        for name in [basis] + turn + ["T", "T_INV"] + back + [basis]:
            circuit.add_gate(name, 0)
        circuit.add_gate("DETECTOR", expr="rec[0]")
        circuit.add_gate("DETECTOR", expr="rec[1]")
        model = magic.model(circuit, merge=False)
        an = model.analysis
        # The raw row of the unseen fault: both axes, no detector.
        sweep = an._sweep
        at = int(np.searchsorted(sweep.instruction, model.noise_instruction[0], "right")) - 1
        ptr, tgt, val, _, _ = sweep.run([at], [0], [1 if unseen == "p" else 0])
        assert tgt.tolist() == [2, 3] and len(set(val.tolist())) == 1
        assert model.num_gauge_shifts == 1
        assert model.num_mechanisms == 1 and model.source(0).startswith(f"N1[{seen}]@")
        assert model.probability.tolist() == [0.02 / (1 - 1 / d)]
        assert sorted(model.f(0)) == [0, 1] and model.tau(0) == {}
        # With a 'd' channel at the same place the gate is kept, with the seen row alone.
        for instr in circuit.operations:
            if instr.name == "N1":
                instr.params = {"prob": 0.01, "noise_channel": "d"}
        model = magic.model(circuit, merge=False)
        assert model.num_mechanisms == 2 and model.num_rows == 2 and model.num_gauge_shifts == 2
        assert model.fault_kind.tolist() == [0 if seen == "f" else 1] * 2


# ------------------------------------------------------------------------------ large d
def reference_rows(circ, place, model, gate, pauli):
    """(f, tau) of a Pauli right after a noise gate from the sparse reference code."""
    d = circ.d
    f, tau = {}, {}
    for q, x, z in pauli:
        fq, tq = sparse.fault_rows(reference_rows.analysis, (place[int(model.noise_instruction[gate])] + 1, q, x, z))
        sparse.dict_add(f, fq, 1, d)
        sparse.dict_add(tau, tq, 1, d)
    return f, tau


@pytest.mark.parametrize("d", LARGE + (5,))
def test_rows_and_laws_agree_with_the_sparse_reference(d):
    """
    At large d, on the circuits of the oracle tests: every stored row equals the row of the
    reference code, and the law of every unit fault, of faults with random coefficients and of
    random fault sets equals the reference law. A fault that the model left out has the trivial
    law in the reference.
    """
    rng = np.random.default_rng(d % 1000)
    kept = left_out = 0
    for circ in oracle_circuits(d) + [circuits.shared_gauge(d), circuits.mid_measure(d)]:
        circuit, place_of_gate = noisy(circ, rng, kinds=("f", "p", "t1", "d2", "t2"), everywhere=True)
        place = {}
        gate = 0
        for index, instr in enumerate(circuit.operations):
            if instr.name in ("N1", "N2"):
                place[index] = place_of_gate[gate]
                gate += 1
        model = magic.model(circuit, merge=False)
        rows = unit_rows(model)
        an = model.analysis
        expect = sparse.analyze(d, circ.n, circ.ops, circ.detectors, compress=False)
        reference_rows.analysis = expect
        compressed = as_sparse(an)
        n_gates = len(model.noise_code)
        stored = {key: r for key, r in rows.items() if model.f(r) or model.tau(r)}
        for (g, q, kind), r in stored.items():
            assert (model.f(r), model.tau(r)) == reference_rows(circ, place, model, g, ((q, 1 - kind, kind),))
            kept += 1
        faults = [(g, gate_paulis(circuit, model, g, rng, d)) for g in rng.integers(n_gates, size=60).tolist()]
        sets = [[f] for f in faults] + [faults[i:i + 3] for i in range(0, 60, 3)]
        for g in range(n_gates):
            code = int(model.noise_code[g])
            for q in model.noise_qudits[g].tolist():
                for kind in {0: (0, 1), 1: (0,), 2: (1,), 3: (0, 1)}.get(code, ()):
                    if q >= 0 and (g, q, kind) not in stored:
                        sets.append([(g, ((q, 1 - kind, kind),))])
                        left_out += 1
        for fault_set in sets:
            F, T, F_ref, T_ref = {}, {}, {}, {}
            for g, pauli in fault_set:
                f, tau = fault_totals(model, rows, g, pauli)
                f_ref, tau_ref = reference_rows(circ, place, model, g, pauli)
                for total, part in ((F, f), (T, tau), (F_ref, f_ref), (T_ref, tau_ref)):
                    sparse.dict_add(total, part, 1, d)
            law = an.law(F, T)
            offset, basis = sparse.law_from_totals(expect, F_ref, T_ref)
            assert (law.offset, law.basis) == (dict(sorted(offset.items())), [dict(sorted(b.items())) for b in basis])
            # The same law from the compressed objects of the analysis with the reference formulas.
            offset, basis = sparse.law_from_totals(compressed, F, T)
            assert law.offset == dict(sorted(offset.items()))
            assert law.basis == [dict(sorted(b.items())) for b in basis]
    assert kept >= 100 and left_out >= 20


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_single_fault_laws_in_closed_form(d):
    """
    Section 10 of the note: the fault X^a Z^b between the first two T gates of the worked example
    is uniform on the line spanned by (1, -1) for a != 0, and the plain shift (-b, b) for a = 0.
    The same fault through the explicit closed form (6.3) of its rows.
    """
    rng = np.random.default_rng(3)
    circ = circuits.worked_example(d)
    circuit = sdim.Circuit(2, d)
    for i, op in enumerate(circ.ops):
        circuit.add_gate(op[0], *op[1:])
        if i == 2:
            circuit.add_gate("N1", 0, prob=0.01)
    circuit.add_gate("DETECTOR", expr="rec[0]")
    circuit.add_gate("DETECTOR", expr="rec[1]")
    model = magic.model(circuit)
    an = model.analysis
    assert model.num_mechanisms == 1 and model.source(0) == "N1[d]@3:q0"
    assert model.probability[0] == 0.01 / (1.0 - float(d) ** -2)
    x_row, z_row = model.rows(0)
    assert (model.f(x_row), model.tau(x_row)) == ({}, {1: 1, 2: 1, 3: 1})
    assert (model.f(z_row), model.tau(z_row)) == ({0: d - 1, 1: 1}, {})
    lam, inv2 = an.lam, (d + 1) // 2
    for a, b in [(0, 1), (1, 0), (2, 0), (1, 1)] + [tuple(int(v) for v in rng.integers(d, size=2)) for _ in range(8)]:
        law = model.law([(0, (a, b))])
        if a == 0:
            assert law == magic.CosetLaw({t: v for t, v in ((0, -b % d), (1, b)) if v}, [])
        else:
            assert law == magic.CosetLaw({}, [{0: 1, 1: d - 1}])
        # (6.3): c f + lam sum_g sigma_g (c^2 tau_g^2 / 2 + c tau_g b_g) img_g, modulo the coins.
        f, tau = model.fault(0, (a, b))
        offset = dict(f)
        for g, t in tau.items():
            weight = lam * int(an.axis_sign[g]) * (t * t * inv2 + t * int(an.axis_phase[g]))
            sparse.dict_add(offset, an.img(g), weight, d)
        for row in law.basis:
            sparse.dict_add(offset, row, -offset.get(min(row), 0), d)
        assert offset == law.offset
    with pytest.raises(ValueError, match="2 rows"):
        model.fault(0, (1,))
    with pytest.raises(ValueError, match="axis 9"):
        an.law({}, {9: 1})
    with pytest.raises(ValueError, match="target 5"):
        an.law({5: 1}, {})


def noisy_memory(d, length, rounds, magic_layer=True):
    """The repetition memory with a T layer (or without it) and circuit-level noise of every subgroup channel."""
    clean = memory_circuit(d, length, rounds)
    circuit = sdim.Circuit(clean.num_qudits, d)
    for instr in clean.operations:
        if not magic_layer and instr.name in ("T", "T_INV", "X", "X_INV", "P", "Z"):
            continue
        if instr.name == "M_X":
            circuit.add_gate("N1", instr.qudit_index, prob=0.003, noise_channel="p")
        circuit.operations.append(instr)
        if instr.name in ("CNOT", "CNOT_INV"):
            circuit.add_gate("N2", instr.qudit_index, instr.target_index, prob=0.002)
        elif instr.name in ("H", "RESET", "T", "T_INV"):
            circuit.add_gate("N1", instr.qudit_index, prob=0.001)
    return circuit


@pytest.mark.parametrize("d", LARGE)
def test_large_d_model_runs_in_seconds(d):
    """
    No cost in d: the model of a distance 15 memory at a large prime has the sizes it has at d = 3.
    The one time bound is loose and catches only a cost that grows with d.
    """
    magic.model(noisy_memory(3, 3, 2))          # compile the kernel
    sizes = {}
    for dim in (3, d):
        circuit = noisy_memory(dim, 15, 15)
        start = time.perf_counter()
        model = magic.model(circuit)
        elapsed = time.perf_counter() - start
        sizes[dim] = (model.num_mechanisms, model.num_rows, len(model.f_target), len(model.tau_axis))
        assert model.analysis.num_axes == 30 and len(model.tau_axis) > 0
        # A row is short: a fault meets a few detectors and the axes of its own data qudits.
        assert np.diff(model.f_ptr).max() <= 6 and np.diff(model.tau_ptr).max() <= 4
    assert sizes[d] == sizes[3]
    assert elapsed < 60.0


@pytest.mark.parametrize("d", SMALL)
def test_noisy_memory_model_matches_the_statevector(d):
    """
    The noisy memory at distance 2 with merged lines: the law of mechanisms of the merged model,
    one generator at a time. The row of a merged line is the unit fault of its first gate scaled
    to a leading 1, so the fault c times the row is a known Pauli at a known place.
    """
    circuit = noisy_memory(d, 2, 2)
    model = magic.model(circuit)
    unit = magic.model(circuit, merge=False)
    unit_row = unit_rows(unit)
    assert model.num_mechanisms < unit.num_mechanisms
    rng = np.random.default_rng(d)
    count = min(model.num_mechanisms, {3: 40, 5: 16, 7: 6}[d])
    rotating = 0
    for m in rng.choice(model.num_mechanisms, size=count, replace=False).tolist():
        rows = list(model.rows(m))
        for r in rows:
            gate, q, kind = int(model.fault_gate[r]), int(model.fault_qudit[r]), int(model.fault_kind[r])
            k = unit_row[(gate, q, kind)]
            first = {**unit.f(k), **{("axis", g): v for g, v in unit.tau(k).items()}}
            mine = {**model.f(r), **{("axis", g): v for g, v in model.tau(r).items()}}
            scale = next(iter(mine.values())) * pow(next(iter(first.values())), -1, d) % d
            assert mine == {t: v * scale % d for t, v in first.items()}
            c = int(rng.integers(1, d))
            law = model.law([(m, [c if other == r else 0 for other in rows])])
            pauli = ((q, c * scale * (1 - kind) % d, c * scale * kind % d),)
            assert points(model, law) == oracle_points(circuit, model, [(gate, pauli)]), (m, r)
            rotating += bool(model.tau(r))
    assert rotating >= 1


@pytest.mark.parametrize("d", (5, 65537))
def test_indices_out_of_range_raise(d):
    """A negative or too large mechanism or row raises IndexError instead of wrapping around."""
    model = magic.model(noisy_memory(d, 3, 2))
    n, k = model.num_mechanisms, model.num_rows
    assert list(model.rows(n - 1)) and model.f(k - 1) is not None and model.tau(np.int64(0)) is not None
    for bad in (-1, n, n + 5):
        for call in (model.rows, model.table, model.source, lambda m: model.fault(m, [])):
            with pytest.raises(IndexError, match=rf"mechanism {bad} is out of range.*{n} mechanisms"):
                call(bad)
        with pytest.raises(IndexError, match=rf"mechanism {bad}"):
            model.law([(bad, [])])
        with pytest.raises(IndexError, match=rf"mechanism {bad}"):
            model.totals([(0, [0] * len(model.rows(0))), (bad, [])])
    for bad in (-1, k):
        for call in (model.f, model.tau):
            with pytest.raises(IndexError, match=rf"row {bad} is out of range.*{k} rows"):
                call(bad)


@pytest.mark.parametrize("d", (5, 65537))
def test_non_integer_coefficients_raise(d):
    """A float or a string coefficient raises a named TypeError. NumPy integers are accepted."""
    model = magic.model(noisy_memory(d, 3, 2))
    m = next(m for m in range(model.num_mechanisms) if len(model.rows(m)) >= 1)
    k = len(model.rows(m))
    ones = [1] * k
    assert model.fault(m, [np.int64(1)] * k) == model.fault(m, ones)
    assert model.law([(m, np.ones(k, dtype=np.int32))]) == model.law([(m, ones)])
    for bad in (1.5, 1.0, "1", np.float64(2.0)):
        coefficients = ones[:-1] + [bad]
        for call in (lambda: model.fault(m, coefficients), lambda: model.totals([(m, coefficients)]),
                     lambda: model.law([(m, coefficients)])):
            with pytest.raises(TypeError, match=rf"coefficient {k - 1} of mechanism {m} .* must be integers"):
                call()
