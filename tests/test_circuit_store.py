"""
The arrays in which a circuit keeps its add_gate calls (sdim.circuit._OperationStore, described in
native/circuit-store.md): the calls and instructions read from them are those of a list of calls, with
sdim._native and without it, and loops, odd calls and appends between reads keep them so.
"""
import copy
import glob
import json
import os
import pickle
import random
import re
import struct
import subprocess
import sys

import numpy as np
import pytest

import sdim.circuit as module
from sdim import Circuit, Program
from sdim.circuit import CircuitInstruction, _OperationStore, operations_of
from sdim.dem import DetectorErrorModel
from sdim.stim_io import from_stim

DIMENSIONS = (2, 3, 5, 7, 65537, 2147483629)


@pytest.fixture(params=["default", "python"])
def appends(request, monkeypatch):
    """The appends and reads of the store in C++ where the extension is loaded, and in Python."""
    if request.param == "python":
        monkeypatch.setattr(module, "_append_known", module._no_append_known)
        monkeypatch.setattr(module, "_NATIVE_STORE", [None])
    return request.param


def random_calls(rng, q, count, n=9):
    """Random calls: (method, name, control, target, params)."""
    calls = []
    for i in range(count):
        method = rng.choice(["add_gate", "add_gates"])
        some = rng.sample(range(n), rng.randint(1, n))
        pick = rng.randrange(12)
        if pick < 3:
            calls.append((method, rng.choice(["H", "h", "P", "X_INV", "R", "M"]), rng.choice([some, some[0]]), None, {}))
        elif pick < 5:
            half = max(1, len(some) // 2)
            a, b = some[:half], some[half:2 * half] or [n]
            if rng.random() < 0.3:
                a, b = a[0], some[1:] or [n]
            calls.append((method, rng.choice(["CNOT", "sum", "CZ_INV", "SWAP"]), a, b, {}))
        elif pick < 7:
            params = rng.choice([{}, {"prob": 0.125}, {"prob": 0.125, "noise_channel": "f"},
                                 {"noise_channel": "p", "prob": 0.25}, {"prob": rng.random()}, {"prob": 0}])
            calls.append((method, "N1", some, None, dict(params)))
        elif pick < 8 and len(some) > 1:
            calls.append((method, "N2", some[0], some[1], rng.choice([{"prob": 0.5}, {}])))
        elif pick < 9:
            calls.append((method, "TICK", None, None, {}))
        elif pick < 10:
            calls.append((method, "MUL", some, None, {"a": rng.randrange(1, q)}))
        elif pick < 11:
            calls.append((method, "DETECTOR", None, None, {"expr": f"rec[{i}]"}))
        else:
            calls.append((method, "LOGICAL_OBSERVABLE", None, None, {}))
    return calls


def build(q, calls, n=10):
    circuit = Circuit(n, q)
    for method, name, control, target, params in calls:
        getattr(circuit, method)(name, control, target, **params)
    return circuit


def expected_calls(circuit, calls):
    """The tuples (without the gate data) that the calls stand for, worked out here."""
    table = circuit.gate_data
    out = []
    for _, name, control, target, params in calls:
        primary = table.aliasMap.get(name.upper(), name.upper())
        gate = table.gateMap[primary]
        controls = [control] if type(control) is int else control
        targets = [target] if type(target) is int else target
        if targets is not None:
            size = max(len(controls), len(targets))
            controls = controls * size if len(controls) == 1 else controls
            targets = targets * size if len(targets) == 1 else targets
        full = dict(params)
        for key, value in (gate.defaults or {}).items():
            full.setdefault(key, value)
        out.append(((None,) if controls is None else controls, targets, gate.gate_id,
                    (controls is not None) + 2 * (targets is not None), list(full.items()), name.upper(), primary))
    return out


def read_calls(blocks):
    return [(*block[:4], list(block[4].items()), *block[6:]) for block in blocks]


def expected_instructions(circuit, calls):
    return [(name_upper, c if kind & 1 else None, t, gate_id, primary, params)
            for controls, targets, gate_id, kind, params, name_upper, primary in expected_calls(circuit, calls)
            for c, t in zip(controls, [None] * len(controls) if targets is None else targets)]


def read_instructions(instructions):
    return [(x.gate_name, x.qudit_index, x.target_index, x.gate_id, x.name, list(x.params.items())) for x in instructions]


@pytest.mark.parametrize("q", DIMENSIONS)
def test_the_calls_read_back_as_they_were_made(appends, q):
    rng = random.Random(q)
    for count in (0, 1, 2, 40, 200):
        calls = random_calls(rng, q, count)
        circuit = build(q, calls)
        store = operations_of(circuit)
        assert type(store) is _OperationStore and not store.odd
        want = expected_calls(circuit, calls)
        assert read_calls(store._tuples()) == want
        assert not store.odd                        # _tuples leaves the arrays in charge
        flat = expected_instructions(circuit, calls)
        assert len(store) == len(flat)
        ends, gate_ids, kinds, params, size, qudits, targets, ends_list = store.block_arrays()
        assert ends.tolist() == ends_list == np.cumsum([len(w[0]) for w in want], dtype=np.int64).tolist()
        assert gate_ids.tolist() == [w[2] for w in want] and kinds.tolist() == [w[3] for w in want]
        assert [list(p.items()) for p in params] == [w[4] for w in want] and size == len(flat)
        assert qudits.tolist() == [f[1] or 0 for f in flat] and targets.tolist() == [f[2] or 0 for f in flat]
        for a in (ends, gate_ids, kinds, qudits, targets):
            assert a.dtype == np.int64 and a.flags.aligned and a.flags.c_contiguous
        some = sorted(rng.sample(range(size), min(size, 20)))
        assert read_instructions([store[i] for i in some]) == [flat[i] for i in some]
        assert read_instructions(store.instructions_at(some)) == [flat[i] for i in some]
        at = store.params_at(np.array(some, dtype=np.int64))
        assert all(p is store[i].params or p is module._EMPTY and not store[i].params for p, i in zip(at, some))
        assert str(circuit) == "\n".join(f"{f[3]} {f[1]} {f[2]}" for f in flat)
        assert read_calls(store.blocks) == want
        assert read_instructions(circuit.operations) == flat


@pytest.mark.parametrize("q", DIMENSIONS)
def test_every_reader_gives_a_call_one_params_dict(appends, q):
    circuit = build(q, random_calls(random.Random(5), q, 60))
    store = operations_of(circuit)
    passes = store.params_list(store.count())
    first = [b[4] for b in store._tuples()]
    assert all(type(p) is dict for p in first) and len(set(map(id, first))) == len(first)
    # The compile passes can read one empty dict for all calls without parameters.
    assert passes == first and all(a is b or a is module._EMPTY and not b for a, b in zip(passes, first))
    assert {} in first and {"expr": "0"} in first
    keep = np.arange(len(store)) % 3 > 0
    for params in (store.block_arrays()[3], store.params_list(store.count())):
        assert params == passes and all(a is b for a, b in zip(passes, params) if a)
    for params in ([b[4] for b in store._tuples()], [store._params(row) for row in range(60)],
                   [b[4] for b in store.prefix(30)._tuples()], [b[4] for b in store.blocks]):
        assert all(a is b for a, b in zip(first, params))
    ids = set(map(id, first))
    assert all(id(b[4]) in ids for b in store.subset(keep)._tuples())
    operations = circuit.operations
    assert {id(x.params) for x in operations} == ids
    first[0]["seen"] = 1
    assert operations[0].params["seen"] == 1 and module._EMPTY == {}


@pytest.mark.parametrize("odd", [False, True])
def test_subset_and_prefix(appends, odd):
    calls = random_calls(random.Random(8), 5, 80)
    store = operations_of(build(5, calls))
    if odd:
        store.blocks[3], store.blocks[40]
        assert sorted(store.odd) == [3, 40]
    flat = read_instructions(store.instructions())
    rng = np.random.default_rng(1)
    for keep in (rng.random(len(flat)) < 0.5, rng.random(len(flat)) < 0.05, np.zeros(len(flat), bool),
                 np.ones(len(flat), bool)):
        kept = store.subset(keep)
        want = [f for f, k in zip(flat, keep) if k]
        assert read_instructions(kept.instructions()) == want and len(kept) == len(want)
        fresh = _OperationStore(kept._tuples())
        for a, b in zip(kept.block_arrays(), fresh.block_arrays()):
            assert np.array_equal(a, b)
    assert read_calls(store.prefix(41)._tuples()) == read_calls(store._tuples(0, 41))
    assert store.prefix(0).count() == 0 and store.prefix(80).count() == 80


def odd_tuples(gate_data):
    class Int(int):
        pass
    head = (gate_data, "H", "H")
    return [([2 ** 63], None, 5, 1, {}, *head), ([True, 1], None, 5, 1, {}, *head), ([Int(3)], None, 5, 1, {}, *head),
            ([1], [2 ** 80], 9, 3, {}, gate_data, "CNOT", "CNOT"), ([1], None, 2 ** 31, 1, {}, *head),
            ([1], None, -1, 1, {}, *head), ([1], None, 5, 1, {}, gate_data, "h", "H"), ((1, 2), None, 5, 1, {}, *head),
            ([1], None, 5, 1, {}, gate_data, "\u0149", "H")]


def test_calls_the_arrays_cannot_hold_are_kept_as_they_are(appends):
    gate_data = Circuit(1, 3).gate_data
    plain = ([4, 5], None, 5, 1, {}, gate_data, "H", "H")
    odd = odd_tuples(gate_data)
    store = _OperationStore([plain, *odd, plain])
    store._packed()
    assert sorted(store.odd) == list(range(1, len(odd) + 1))
    got = store._tuples()
    assert got[1:-1] == odd and all(a is b for a, b in zip(got[1:-1], odd)) and got[0] == got[-1] == plain
    assert store.block_arrays() is None and len(store) == sum(len(b[0]) for b in got)
    assert [x.qudit_index for x in store.instructions()] == [c for b in got for c in b[0]]
    assert type(store._tuples()[2][0][0]) is bool


def test_params_come_back_with_their_objects(appends):
    gate_data = Circuit(1, 3).gate_data
    text, table = "".join(["re", "c[0]"]), {(1, 0): 0.5}
    own = "".join(["not ", "interned"])
    values = [{}, {"a": text}, {"a": text, "b": -0.0}, {"a": 0.0}, {"a": -0.0}, {"a": table}, {"a": (1, 2)}, {"a": None},
              {"a": [1]}, {own: 1}, {"a": True}, {"a": 1}, {"a": 1.0}, {"b": 1, "a": 2}, {"a": 1, "b": 2}]
    store = _OperationStore([([0], None, 5, 1, dict(v), gate_data, "H", "H") for v in values])
    got = [b[4] for b in store._tuples()]
    assert [repr(g) for g in got] == [repr(v) for v in values]
    assert all(x is y for g, v in zip(got, values) for x, y in zip(g.values(), v.values()) if type(y) is not float)
    assert all(x is y for g, v in zip(got, values) for x, y in zip(g, v))


def test_blocks_reads_and_replaces_calls(appends):
    circuit = build(3, [("add_gate", "H", [1, 2, 3], None, {}), ("add_gate", "CNOT", [1, 2], [4, 5], {}),
                        ("add_gate", "N1", [0], None, {"prob": 0.5})])
    store = operations_of(circuit)
    blocks = store.blocks
    assert len(blocks) == 3 and blocks[-1] is blocks[2] and [b[2] for b in reversed(blocks)] == [17, 9, 5]
    assert blocks[:2] == [blocks[0], blocks[1]] and blocks[::-2] == [blocks[2], blocks[0]]
    with pytest.raises(IndexError):
        blocks[3]
    blocks[1][1][0] = 7
    store.blocks[0] = ([8, 9], *blocks[0][1:])      # another number of qudits than before
    assert store.block_arrays()[5].tolist() == [8, 9, 1, 2, 0] and store.block_arrays()[6].tolist() == [0, 0, 7, 5, 0]
    assert [store[i].qudit_index for i in range(5)] == [8, 9, 1, 2, 0]
    circuit.add_gate("H", [3, 4])
    assert [store[i].qudit_index for i in range(7)] == [8, 9, 1, 2, 0, 3, 4]
    assert [x.qudit_index for x in circuit.operations] == [8, 9, 1, 2, 0, 3, 4]


def test_the_rows_of_both_versions_are_the_layout_of_the_note():
    Circuit(1, 3).add_gate("H", 0)
    if module._NATIVE_STORE[0] is None:
        pytest.skip("needs sdim._native")
    calls = [("add_gate", "H", [1, 2], None, {}), ("add_gate", "CNOT", 1, [2, -3], {}),
             ("add_gate", "DETECTOR", None, None, {"expr": "rec[0]"}), ("add_gate", "H", 7, None, {})]
    rows = [struct.pack("=iiqqii", *row) for row in ((5, 0, 2, -1, 1, 0), (9, 1, 4, -1, 3, 0), (19, 2, 5, 0, 0, 0),
                                                    (5, 0, 6, -1, 1, 0))]
    for native in (True, False):
        with pytest.MonkeyPatch.context() as patch:
            if not native:
                patch.setattr(module, "_append_known", module._no_append_known)
                patch.setattr(module, "_NATIVE_STORE", [None])
            store = operations_of(build(3, calls))
            store._packed()
            # The Python version keeps the dict of every call, a slot per row.
            assert bytes(store.rows) == b"".join(rows if native else [
                row[:16] + struct.pack("=q", i) + row[24:] for i, row in enumerate(rows)])
            assert bytes(store.qudits) == struct.pack("=6q", 1, 2, 1, 1, 0, 7)
            assert bytes(store.targets) == struct.pack("=6q", 0, 0, 2, -3, 0, 0)
            assert store.params == (["rec[0]"] if native else [{}, {}, {"expr": "rec[0]"}, {}])
            assert [h[1:] for h in store.heads] == [
                (5, "H", "H", (), ()), (9, "CNOT", "CNOT", (), ()),
                (19, "DETECTOR", "DETECTOR", ("expr",) if native else (), ())]


def test_a_changed_gate_table_is_read_again():
    """Each call takes the name that GateData.get_gate_name finds now, whatever the calls before it found."""
    def first_name(circuit, name):
        table = circuit.gate_data
        return table.get_gate_name(table.gateMap[name].gate_id)

    def same_id(gates):
        gates["X"].gate_id = gates["CNOT"].gate_id

    def new_dict(gates):
        gates["X"].__dict__ = dict(gates["X"].__dict__, gate_id=gates["CNOT"].gate_id)

    def new_gate(gates):
        gates["X"] = copy.copy(gates["CNOT"])

    def moved(gates):
        same_id(gates)
        gates["X"] = gates.pop("X")         # now after CNOT

    def new_class(gates):
        same_id(gates)
        gates["X"].__class__ = type("Changed", (type(gates["X"]),), {"gate_id": property(lambda gate: 1)})
        assert gates["X"].gate_id == 1

    names = set()
    for change in (same_id, new_dict, new_gate, moved, new_class):
        for calls_before in (0, 1, 3):
            circuit = Circuit(2, 3)
            for _ in range(calls_before):
                circuit.add_gate("CNOT", 0, 1)
                circuit.add_gate("H", 0)
            change(circuit.gate_data.gateMap)
            want = first_name(circuit, "CNOT")
            circuit.add_gate("CNOT", 0, 1)
            circuit.add_gate("CNOT", 1, 0)
            assert [op.name for op in circuit.operations[-2:]] == [want] * 2, (change.__name__, calls_before)
            names.add(want)
            # Another circuit's table is as it was.
            other = Circuit(2, 3)
            other.add_gate("CNOT", 0, 1)
            assert other.operations[0].name == "CNOT"
    assert names == {"X", "CNOT"}


def test_equal_values_share_a_slot():
    if module._append_known is module._no_append_known:
        pytest.skip("the known calls run in Python")
    circuit = Circuit(3, 3)
    for i in range(50):
        circuit.add_gate("N1", [0, 1], prob=0.25)
        circuit.add_gate("N2", 0, 1, prob=float("0.125"))
        circuit.add_gate("TICK")
    store = operations_of(circuit)
    assert len(store.heads) == 3 and len(store.params) <= 4


def test_calls_that_take_turns_between_values_share_their_slots():
    if module._append_known is module._no_append_known:
        pytest.skip("the known calls run in Python")
    circuit = Circuit(3, 3)
    for i in range(20):
        # Each line of a round has its own value, and two parameters take one slot together.
        circuit.add_gate("N1", [0, 1], prob=float("0.25"), noise_channel="d")
        circuit.add_gate("H", 0)
        circuit.add_gate("N1", 2, prob=float("0.125"), noise_channel="f")
        circuit.add_gate("CNOT", 0, 1)
        circuit.add_gate("N1", [0, 2], prob=float("0.25"), noise_channel="d")
    store = operations_of(circuit)
    assert len(store.heads) == 3 and len(store.params) == 2
    again = [(op.name, op.params) for op in circuit.operations if op.name == "N1"]
    assert [p for _, p in again[:4]] == [{"prob": 0.25, "noise_channel": "d"}] * 2 + [
        {"prob": 0.125, "noise_channel": "f"}, {"prob": 0.25, "noise_channel": "d"}]


# Loops.


def loop_tree(rng, depth=0):
    """A random list of calls and loops, (repetitions, tree)."""
    tree = []
    for _ in range(rng.randint(0, 4)):
        if depth < 4 and rng.random() < 0.45:
            tree.append((rng.choice([0, 1, 2, 3, 5]), loop_tree(rng, depth + 1)))
        else:
            tree.extend(random_calls(rng, 5, rng.randint(1, 3)))
    return tree


def fill(circuit, tree):
    store = operations_of(circuit)
    for item in tree:
        if len(item) == 2:
            native = module._NATIVE_STORE[0]
            if native is not None and len(item[1]) % 2:
                native.store_open_loop(store, item[0])
                fill(circuit, item[1])
                native.store_close_loop(store)
            else:
                store._open_loop(item[0])
                fill(circuit, item[1])
                store._close_loop()
        else:
            method, name, control, target, params = item
            getattr(circuit, method)(name, control, target, **params)


def written_out(tree):
    out = []
    for item in tree:
        out.extend(written_out(item[1]) * item[0] if len(item) == 2 else [item])
    return out


@pytest.mark.parametrize("seed", range(40))
def test_loops_read_as_their_calls_written_out(appends, seed):
    rng = random.Random(seed)
    tree = loop_tree(rng) + [(3, loop_tree(rng, 2)), *random_calls(rng, 5, 1)]
    circuit = Circuit(10, 5)
    fill(circuit, tree)
    store = operations_of(circuit)
    assert store.folded
    plain = build(5, written_out(tree))
    want = operations_of(plain)
    assert store.count() == want.count() and not store.folded
    assert read_calls(store._tuples()) == read_calls(want._tuples())
    params = [b[4] for b in store._tuples()]
    assert len(set(map(id, params))) == len(params)     # each round has its own, as calls written out
    for a, b in zip(store.block_arrays(), want.block_arrays()):
        assert np.array_equal(a, b)
    circuit.add_gate("H", 1)
    plain.add_gate("H", 1)
    assert pickle.dumps(circuit) == pickle.dumps(plain)


def test_loops_hold_odd_calls_and_dicts(appends):
    circuit = Circuit(4, 3)
    store = operations_of(circuit)
    own = "".join(["not ", "interned"])
    gate_data = circuit.gate_data
    store._open_loop(3)
    circuit.add_gate("H", 2 ** 70)
    store.append(([1], None, 5, 1, {own: 1}, gate_data, "H", "H"))
    circuit.add_gate("H", 1)
    store._close_loop()
    got = store._tuples()
    assert [b[0][0] for b in got] == [2 ** 70, 1, 1] * 3
    assert [b[4] for b in got] == [{}, {own: 1}, {}] * 3
    assert len({id(b[4]) for b in got}) == 9 and len({id(b[0]) for b in got}) == 9


def test_a_loop_has_one_row_and_its_body(appends):
    circuit = Circuit(4, 3)
    store = operations_of(circuit)
    circuit.add_gate("H", 0)
    store._open_loop(10 ** 12)
    circuit.add_gate("H", [1, 2])
    store._open_loop(0)
    circuit.add_gate("H", 3)
    store._close_loop()
    store._close_loop()
    circuit.add_gate("H", 0)
    if store.pending:
        store._pack()
    rows = [struct.unpack_from("=iiqqii", store.rows, 32 * i) for i in range(6)]
    assert [r[0] for r in rows] == [5, -1, 5, -1, 5, 5] and [r[2] for r in rows] == [1, 1, 3, 3, 4, 5]
    assert (rows[1][3], rows[1][5]) == (10 ** 12, 3) and (rows[3][3], rows[3][5]) == (0, 1)
    before = bytes(store.rows)
    for read in (store.count, store.block_arrays, store.instructions, lambda: circuit.operations, lambda: str(circuit)):
        with pytest.raises(OverflowError, match="too many operations"):
            read()                                  # 10**12 rows are refused before anything is made
        assert bytes(store.rows) == before and not store.closed
    circuit.add_gate("H", 1)
    assert (len(store.rows) >> 5) + len(store.pending) == 7


def test_calls_packed_in_parts_and_at_once():
    """Without the extension: each read packs the calls made since the one before."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "_append_known", module._no_append_known)
        patch.setattr(module, "_NATIVE_STORE", [None])
        rng = random.Random(3)
        calls = random_calls(rng, 5, 120)
        whole, parts = build(5, calls), Circuit(10, 5)
        odd = odd_tuples(parts.gate_data)
        for i, call in enumerate(calls):
            getattr(parts, call[0])(*call[1:4], **call[4])
            if rng.random() < 0.2:
                assert operations_of(parts)._packed() == i + 1 and not operations_of(parts).pending
        for name in ("rows", "qudits", "targets", "params"):
            operations_of(whole)._packed(), operations_of(parts)._packed()
            assert getattr(operations_of(whole), name) == getattr(operations_of(parts), name)
        # A call among plain ones that looks like one of them, but is not plain.
        head = (parts.gate_data, "H", "H")
        plain = ([4, 5], None, 5, 1, {}, *head)
        for block in [*odd, ([], None, 5, 1, {}, *head), ([1], [2], 5, 1, {}, *head), ([1], None, 5, 1, None, *head),
                      ([1], None, True, 1, {}, *head), ([1], None, 5, True, {}, *head)]:
            store = _OperationStore([plain, block, plain])
            assert store._packed() == 3 and list(store.odd) == [1] and store.odd[1] is block
            assert store._tuples() == [plain, block, plain]


def test_a_store_filled_before_the_extension_is_loaded_goes_on_natively():
    circuit = Circuit(3, 3)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "_append_known", module._no_append_known)
        patch.setattr(module, "_NATIVE_STORE", [None])
        circuit.add_gate("H", [0, 1])
        circuit.add_gate("CNOT", 0, 1)
    for i in range(3):
        circuit.add_gate("CNOT", [0, 1], 2)
        circuit.add_gate("N1", 0, prob=0.5)
    assert [(x.gate_name, x.qudit_index, x.target_index) for x in circuit.operations] == [
        ("H", 0, None), ("H", 1, None), ("CNOT", 0, 1), *[("CNOT", 0, 2), ("CNOT", 1, 2), ("N1", 0, None)] * 3]


def test_deep_loops_do_not_recurse(appends):
    circuit = Circuit(2, 3)
    store = operations_of(circuit)
    for _ in range(3000):
        store._open_loop(1)
    circuit.add_gate("H", 1)
    for _ in range(3000):
        store._close_loop()
    assert store.count() == 1 and store[0].qudit_index == 1


def test_a_loop_that_is_open_or_wrong_is_refused(appends):
    circuit = Circuit(2, 3)
    store = operations_of(circuit)
    circuit.add_gate("H", 1)
    for times in (-1, 2 ** 63):
        with pytest.raises(ValueError):
            store._open_loop(times)
    with pytest.raises(ValueError, match="no loop is open"):
        store._close_loop()
    assert store.count() == 1
    store._open_loop(2)
    circuit.add_gate("H", 0)
    with pytest.raises(ValueError, match="not closed"):
        circuit.operations
    assert not store.closed
    store._close_loop()
    assert [x.qudit_index for x in circuit.operations] == [1, 0, 0]


# Appends between reads, views of the buffers, and appends that are refused.


@pytest.mark.parametrize("q", DIMENSIONS)
def test_appends_and_compiles_in_turn(appends, q):
    circuit = Circuit(3, q)
    calls = []
    views = []
    for i in range(12):
        for call in (("add_gate", "H", [0, 1], None, {}), ("add_gate", "CNOT", 0, 2, {}),
                     ("add_gate", "N1", [1], None, {"prob": 0.25}), ("add_gate", "M", [0, 2], None, {}),
                     ("add_gate", "DETECTOR", None, None, {"expr": f"rec[{2 * i}] - rec[{2 * i}]"})):
            circuit.add_gate(call[1], call[2], call[3], **call[4])
            calls.append(call)
        store = operations_of(circuit)
        if type(store) is _OperationStore:
            size = len(store)
            views.append((np.frombuffer(store.qudits, dtype=np.int64), size))
            for x, y in zip(store.block_arrays(), operations_of(build(q, calls, 3)).block_arrays()):
                assert np.array_equal(x, y)
        Program(circuit).simulate(shots=2, show_measurement=False)     # makes the list without the extension
    whole = views[-1][0]
    for view, size in views:
        assert view.ctypes.data % 8 == 0 and np.array_equal(view, whole[:size])     # still the circuit of then
    assert pickle.dumps(circuit) == pickle.dumps(build(q, calls, 3))


def test_a_refused_call_changes_nothing(appends):
    circuit = build(3, random_calls(random.Random(2), 3, 10))
    store = operations_of(circuit)
    store._packed()
    state = (bytes(store.rows), bytes(store.qudits), bytes(store.targets), list(map(id, store.params)), dict(store.odd))
    for args, params in ((("CNOT", [1, 2], [2, 2]), {}), (("CNOT", [1, 2, 3], [4, 5]), {}), (("CNOT", 1, 1), {}),
                         (("H", [1, None]), {}), (("H", ["x"]), {}), (("H", [1.5]), {}), (("NOPE", 1), {}),
                         (("N1", 1), {"prob": 2.0}), (("N1", 1), {"probability": 0.5}), (("CNOT", 1), {}),
                         (("H", 1, 2), {}), (("N1", 1), {"pauli_probs": {"X": 7.0}}), (("CNOT", 2 ** 70, 2 ** 70), {})):
        for method in (circuit.add_gate, circuit.add_gates):
            with pytest.raises((ValueError, TypeError)):
                method(*args, **params)
    circuit.add_gate("H", [])
    assert store._packed() == 10
    assert state == (bytes(store.rows), bytes(store.qudits), bytes(store.targets), list(map(id, store.params)),
                     dict(store.odd))


def test_a_full_store_refuses_the_next_row(appends, monkeypatch):
    if module._NATIVE_STORE[0] is not None:
        pytest.skip("the limit of the C++ version needs 2**31 rows")
    monkeypatch.setattr(module, "_MAX_ROWS", 3)
    circuit = Circuit(2, 3)
    for i in range(3):
        circuit.add_gate("H", 1)
    for call in (lambda: circuit.add_gate("H", 1), lambda: operations_of(circuit)._open_loop(2)):
        with pytest.raises(OverflowError, match="at most"):
            call()
    assert len(circuit.operations) == 3


PICKLES = """
import hashlib, json, pickle, random, sys
sys.path.insert(0, "tests")
import test_circuit_store as t
out = []
for q in t.DIMENSIONS:
    circuit = t.build(q, t.random_calls(random.Random(q), q, 150))
    arrays = t.operations_of(circuit).block_arrays()
    digest = hashlib.sha256()
    for k in (0, 1, 2, 5, 6):
        digest.update(arrays[k].tobytes())
    digest.update(repr((arrays[3], arrays[4], arrays[7])).encode())
    digest.update(pickle.dumps(circuit))
    out.append(digest.hexdigest())
print(json.dumps(out))
"""


def test_the_same_bytes_with_and_without_the_extension():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    outs = []
    for off in ("", "1"):
        env = dict(os.environ, SDIM_NO_NATIVE=off, PYTHONPATH=root)
        done = subprocess.run([sys.executable, "-c", PICKLES], cwd=root, env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        outs.append(json.loads(done.stdout))
    assert outs[0] == outs[1]


def test_pickle_and_copies_are_those_of_a_list():
    calls = random_calls(random.Random(4), 7, 60)
    circuit = build(7, calls)
    listed = Circuit(10, 7, None, circuit.gate_data)
    listed.operations = [CircuitInstruction(circuit.gate_data, x.gate_name, x.qudit_index, x.target_index, params=x.params)
                         for x in operations_of(circuit).instructions()]
    assert read_instructions(pickle.loads(pickle.dumps(circuit)).operations) == read_instructions(listed.operations)
    assert read_instructions(copy.deepcopy(build(7, calls)).operations) == read_instructions(listed.operations)


# Sums of records kept as numbers, against the text that sdim.stim_io writes.


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = sorted(glob.glob(os.path.join(ROOT, "tests", "testdata", "**", "*.stim"), recursive=True))


def append_terms(circuit, name, records, coefs, before):
    """A DETECTOR or LOGICAL_OBSERVABLE from numbers, in C++ or in Python."""
    store, gate_data = operations_of(circuit), circuit.gate_data
    head = (gate_data, gate_data.gateMap[name].gate_id, name, name)
    native = module._NATIVE_STORE[0]
    if native is not None:
        native.store_terms_row(store, *head, records, coefs, circuit.dimension, before)
    else:
        store._append_terms((*head, ("expr",), (None,)), None, records, coefs, circuit.dimension, before)


def append_record(circuit, name, given, keys, fixed, qudits, record, before):
    store, gate_data = operations_of(circuit), circuit.gate_data
    head = (gate_data, gate_data.gateMap[name].gate_id, name, given, tuple(map(sys.intern, keys)), fixed)
    native = module._NATIVE_STORE[0]
    if native is not None:
        native.store_record_row(store, *head, qudits or [], record, before)
    else:
        store._append_terms(head, qudits, [record], [1], circuit.dimension, before)


def terms_of(text):
    return [(int(c or 1), int(k)) for c, k in re.findall(r"(?:(\d+)\*)?rec\[(\d+)\]", text)]


def from_numbers(circuit, seed=0):
    """The circuit with every sum of absolute records appended again from shuffled, split terms."""
    rng, q, before = random.Random(seed), circuit.dimension, 0
    out = Circuit(circuit.num_qudits, q)
    for block in operations_of(circuit)._tuples():
        controls, targets, _, kind, params, _, name_upper, name = block
        if name in ("DETECTOR", "LOGICAL_OBSERVABLE"):
            records, coefs = [], []
            for c, k in terms_of(params["expr"]):
                part = rng.randrange(-3, 4)
                records += [k - before, k - before]
                coefs += [part, c - part + q * rng.randrange(-2, 3)]
            if before:
                records += [-1, -1, -before]        # terms that cancel mod q
                coefs += [1, q - 1, 3 * q]
            order = rng.sample(range(len(records)), len(records))
            append_terms(out, name, [records[i] for i in order], [coefs[i] for i in order], before)
        elif name in ("FEEDBACK", "DECISION"):
            fixed = tuple(None if key == "rec" else value for key, value in params.items())
            append_record(out, name, name_upper, tuple(params), fixed, controls if kind & 1 else None,
                          params["rec"] - before, before)
        else:
            operations_of(out).append((controls, targets, block[2], kind, dict(params), out.gate_data, name_upper, name))
        before += len(controls) if name in ("M", "M_X") else 0
    return out


def test_the_repository_has_stim_files():
    assert len(FILES) >= 20


@pytest.mark.parametrize("path", FILES, ids=lambda p: os.path.relpath(p, ROOT))
def test_terms_give_the_text_of_the_reader(appends, path):
    with open(path) as f:
        text = f.read()
    read = 0
    for q in DIMENSIONS:
        try:
            circuit = from_stim(text, dimension=q)
        except ValueError:
            continue            # an instruction that the reader refuses at this dimension
        read += 1
        circuit = circuit[0] if isinstance(circuit, tuple) else circuit
        want = [(b[4], b[6], b[7]) for b in operations_of(circuit)._tuples()]
        made = from_numbers(circuit)
        got = operations_of(made)._tuples()
        assert [(b[4], b[6], b[7]) for b in got] == want
        assert [list(b[4]) for b in got] == [list(w[0]) for w in want]
        # The text stays as it is when circuits are joined or repeated.
        one, two, three = (from_numbers(circuit, seed) for seed in range(3))
        for a, b in ((one + two, circuit + circuit), (three * 3, circuit * 3)):
            assert read_instructions(a.operations) == read_instructions(b.operations)
    assert read


def random_program(rng, q, depth=0, least=0):
    """
    A random program in measurements and sums of records: ("M", qudits), ("R", qudit), ("D", lookbacks),
    ("F", lookback, qudit), ("O", index, lookbacks), ("K", lookback) and ("L", rounds, program).  Returns
    it and a lower bound on the records at its end.
    """
    out = []
    for _ in range(rng.randint(2, 6)):
        kind = rng.choice("MMRDDDFKL")
        if kind == "M":
            qudits = rng.sample(range(5), rng.randint(1, 5))
            out.append(("M", qudits))
            least += len(qudits)
        elif kind == "R":
            out.append(("R", rng.randrange(5)))
        elif kind == "D":
            out.append(("D", [-rng.randint(1, least) for _ in range(rng.randint(0, 5))] if least else []))
        elif kind in "FK" and least and q == 2:
            out.append((kind, -rng.randint(1, least), rng.randrange(5)))
        elif kind == "L" and depth < 3:
            body, end = random_program(rng, q, depth + 1, least)
            out.append(("L", rng.randint(1, 4), body))
            least = end
    return out, least


def stim_text(program, indent=""):
    lines = []
    for item in program:
        if item[0] == "M":
            lines.append("M " + " ".join(map(str, item[1])))
        elif item[0] == "R":
            lines.append(f"R {item[1]}")
        elif item[0] == "D":
            lines.append("DETECTOR " + " ".join(f"rec[{k}]" for k in item[1]))
        elif item[0] == "F":
            lines.append(f"CZ rec[{item[1]}] {item[2]}")
        elif item[0] == "K":
            lines.append(f"DECISION({item[2]}) rec[{item[1]}]")
        else:
            lines += [f"REPEAT {item[1]} {{", *stim_text(item[2], indent + "    "), "}"]
    return [indent + line for line in lines]


def fill_program(circuit, program, templates, before=0):
    """The same program into a store with its loops folded."""
    for item in program:
        if item[0] == "M":
            for q in item[1]:
                circuit.add_gate("M", q)
        elif item[0] == "R":
            circuit.add_gate("RESET", item[1])
        elif item[0] == "D":
            append_terms(circuit, "DETECTOR", item[1], [1] * len(item[1]), before)
        elif item[0] in "FK":
            name, given, params, qudits = templates[item[0]]
            fixed = tuple(None if key == "rec" else item[2] if key == "index" else value for key, value in params)
            append_record(circuit, name, given, tuple(key for key, _ in params), fixed,
                          [item[2]] if qudits else None, item[1], before)
        else:
            store = operations_of(circuit)
            store._open_loop(item[1])
            after = fill_program(circuit, item[2], templates, before)
            store._close_loop()
            before += item[1] * (after - before)
        before += len(item[1]) if item[0] == "M" else 0
    return before


@pytest.mark.parametrize("q", DIMENSIONS)
def test_terms_in_loops_give_the_text_of_the_reader(appends, q):
    rng = random.Random(q)
    folded = detectors = 0
    for _ in range(25):
        program, _ = random_program(rng, q)
        program.append(("M", [0, 1, 2, 3, 4]))          # the reader's circuits have five qudits
        read = from_stim("\n".join(stim_text(program)), dimension=q)
        read = read[0] if isinstance(read, tuple) else read
        templates = {}
        if q == 2:
            sample = from_stim("M 0\nCZ rec[-1] 1\nDECISION(0) rec[-1]")
            sample = sample[0] if isinstance(sample, tuple) else sample
            for kind, name in (("F", "FEEDBACK"), ("K", "DECISION")):
                block, = [b for b in operations_of(sample)._tuples() if b[7] == name]
                templates[kind] = (name, block[6], tuple(block[4].items()), block[3] & 1)
        circuit = Circuit(5, q)
        fill_program(circuit, program, templates)
        folded += operations_of(circuit).folded
        assert read_instructions(operations_of(circuit).instructions()) == read_instructions(read.operations)
        detectors += sum(x.name == "DETECTOR" for x in read.operations)
        assert pickle.dumps([x.params for x in circuit.operations]) == pickle.dumps([x.params for x in read.operations])
        again = Circuit(5, q)
        fill_program(again, program, templates)
        joined, want = Circuit(5, q) + again, Circuit(5, q) + read
        assert read_instructions((joined + again).operations) == read_instructions((want + read).operations)
        assert read_instructions((again * 2).operations) == read_instructions((read * 2).operations)
    assert folded > 5 and detectors > 50


def test_a_term_that_is_no_record_is_refused(appends):
    circuit = Circuit(2, 5)
    store = operations_of(circuit)
    circuit.add_gate("M", [0, 1])
    for records in ([-3], [0], [-1, 4]):
        with pytest.raises(ValueError, match="is not one of the 2 records before it"):
            append_terms(circuit, "DETECTOR", records, [1] * len(records), 2)
    assert store._packed() == 1 and not store.term_ends
    store._open_loop(3)
    append_terms(circuit, "DETECTOR", [-3], [1], 2)
    circuit.add_gate("M", 0)
    store._close_loop()
    rows = bytes(store.rows)
    with pytest.raises(ValueError, match="past the first record"):
        circuit.operations
    assert bytes(store.rows) == rows and store.folded and not store.closed


def test_terms_that_cancel_and_empty_sums(appends):
    circuit = Circuit(1, 5)
    circuit.add_gate("M", [0] * 10)
    for records, coefs in (([-3, -1], [1, 4]), ([], []), ([-1, -1], [2, 3]), ([-2, -1, -2], [4, -1, 1]), ([-1], [2 ** 62])):
        append_terms(circuit, "DETECTOR", records, coefs, 10)
    assert [b[4]["expr"] for b in operations_of(circuit)._tuples()[1:]] == [
        "rec[7] + 4*rec[9]", "0", "0", "4*rec[9]", f"{2 ** 62 % 5}*rec[9]"]


def test_compiling_terms_gives_what_the_text_gives(appends):
    text = ("REPEAT 5 {\nR 0 1\nH 0\nDEPOLARIZE1(0.125) 0 1\nCX 0 1\nM 0 1\nDETECTOR rec[-1] rec[-2]\n}\n"
            "R 2\nDEPOLARIZE1(0.25) 2\nM 2\nDETECTOR rec[-1]\nDETECTOR")
    for q in (2, 3, 5):
        read = from_stim(text if q == 2 else text.replace("H 0\n", ""), dimension=q)
        numbers = from_numbers(read)
        model = str(DetectorErrorModel.from_circuit(numbers))
        assert model == str(DetectorErrorModel.from_circuit(read)) and model.count("ERROR(") > 2


def test_copies_and_pickles_of_terms(appends):
    read = from_stim("M 0 1\nDETECTOR rec[-1] rec[-2]\nDETECTOR\nM 0\nDETECTOR rec[-1]", dimension=3)
    want = read_instructions(from_stim("M 0 1\nDETECTOR rec[-1] rec[-2]\nDETECTOR\nM 0\nDETECTOR rec[-1]",
                                       dimension=3).operations)
    for duplicate in (copy.copy, copy.deepcopy, lambda c: pickle.loads(pickle.dumps(c)), lambda c: c * 1):
        circuit = from_numbers(read)
        other = duplicate(circuit)
        assert read_instructions(other.operations) == want == read_instructions(circuit.operations)
    assert pickle.dumps(from_numbers(read)) == pickle.dumps(from_numbers(read, seed=5))


def test_the_c_functions_check_their_store():
    Circuit(1, 3).add_gate("H", 0)
    native = module._NATIVE_STORE[0]
    if native is None:
        pytest.skip("needs sdim._native")
    circuit = Circuit(1, 5)
    for call in (lambda: native.store_append(circuit, ()), lambda: native.store_params(circuit, 0),
                 lambda: native.store_arrays([]), lambda: native.store_open_loop({}, 1)):
        with pytest.raises(TypeError):
            call()
    store = operations_of(circuit)
    with pytest.raises(IndexError):
        native.store_params(store, 0)


@pytest.mark.parametrize("q", DIMENSIONS)
def test_a_first_error_model_makes_no_dict_for_a_detector(appends, q):
    def make():
        circuit = Circuit(3, q)
        for k in range(4):
            circuit.add_gate("RESET", [0, 1, 2])
            circuit.add_gate("N1", [0, 1], prob=0.125, noise_channel="f")
            circuit.add_gate("N1", 2, prob=0.125, noise_channel="f")
            circuit.add_gate("N1", 1, prob=0.25, noise_channel="p")
            circuit.add_gate("N2", 0, 1, prob=0.125)
            circuit.add_gate("M", [0, 1, 2])
            circuit.add_gate("DETECTOR", expr=f"rec[{3 * k}] + rec[{3 * k + 1}]")
            circuit.add_gate("DETECTOR", expr=f"rec[{3 * k + 2}]", label=f"last {k}")
        circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[0]")
        return circuit

    want = make()
    want.operations                                     # its model is made from the instructions
    circuit = make()
    store = operations_of(circuit)
    store._packed()
    rows, params = bytes(store.rows), store.params[:]
    model = DetectorErrorModel.from_circuit(circuit)
    if module._NATIVE_STORE[0] is not None:
        assert bytes(store.rows) == rows and store.params == params
    listed = DetectorErrorModel.from_circuit(want)
    assert str(model) == str(listed) and str(model).count("ERROR(") > 4
    assert model.detector_labels == listed.detector_labels and "last 3" in model.detector_labels
    assert read_instructions(circuit.operations) == read_instructions(want.operations)
