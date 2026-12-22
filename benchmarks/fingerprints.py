"""
SHA-256 fingerprints of sdim's and shepherd's seeded outputs.

A change that must not alter any output (a faster kernel, a native extension, a refactor) is
checked by taking the fingerprints before and after it and comparing them. This script takes them
at the qudit dimensions q = 2, 3, 5, 7, 65537, 1000003 and 2147483629 on small memory circuits of
the comparison harness (benchmarks/compare/circuits.py) and on shepherd's own memory circuits.

What is hashed, for each q and circuit:

1. The circuit text (`str(Circuit)`).
2. The frame sampler: `Program.sample_detectors` (detectors and observables, int64 and
   dtype="auto"), `Program.sample_measurements`, and the measurement values and detector arrays of
   `Program.simulate(shots, raw_detector_output=True)`.
3. A tableau run: the values and deterministic flags of `Program.simulate(force_tableau=True)`.
4. The DEM text (`str(DetectorErrorModel.from_circuit(circuit))`), and its `to_lines` and
   `to_generator_lines` output (probabilities as exact float bytes, and the generators).
5. The DEM sampler: `CompiledDemSampler.sample` (int64 and dtype="auto"), its fired lists,
   `sample_sparse`, and `DetectorErrorModel.sample`.
6. The predictions of every shepherd decoder on the DEM sampler's shots. A decoder that refuses
   the circuit is recorded as "skip: <exception type>: <first line of its message>".
7. The `Task.strong_id` of every shepherd decoder name on the circuit.

Opt-in outputs have separate keys: the fast DEM walk, the program's DEM method, packed qubit
samples, and fast PyMatching predictions (including a shepherd even-distance memory with ties).

shepherd's memory circuits (`Study` with the "ler" experiment) add their DEM text and task ids.
Circuits with T gates, at q = 2 and at every odd q of the list, add the text of their `sdim.magic`
detector error model, the output of `sdim.magic.compile_sampler`, and their shepherd task ids
(every decoder, and the exact correction where a decoder offers it).

The features of the xtim parity work have keys under `q=<q>/parity/` at q = 2, 3, 5 and 2147483629
(`parity_fingerprints`): a circuit with every new gate (its text, circuit file, `sdim.magic` model
text, lines and samples), the decompositions of `sdim._magic_gates`, `sdim.attempts` and the
segment port on the bundled examples, the bundled example files, and at q = 2 the Stim reader and
writer. Every one of them hashes integers or exact text.

Every hash covers the dtype and shape of an array as well as its bytes, so a change of dtype
counts as a change. The random seeds are fixed, so two runs of this script on one checkout print
the same fingerprints.

Usage:
    python benchmarks/fingerprints.py                     # print the fingerprints
    python benchmarks/fingerprints.py --write             # write benchmarks/fingerprints.json
    python benchmarks/fingerprints.py --check             # compare against that file
    python benchmarks/fingerprints.py --check --q 3 65537 # only some dimensions
    python benchmarks/fingerprints.py --check --all-modes # every backend and instruction set

`--check` exits with status 1 if any fingerprint differs from the file or is missing from it, and
names each one. With `--q`, only the keys of those dimensions are compared.

At q=65537 the exact `to_lines` output contains up to 5,308,494 merged mechanisms per circuit.
It is the full public model, not the dimension-independent generator approximation. It is hashed a
batch of lines at a time (`to_lines_model`), and the comparison circuits at this dimension run in
fresh processes, so a check needs under 2 GiB.

`--all-modes` runs the check in one process per mode: with the C++ extension at its default
instruction set (when it is built), with numba alone (SDIM_NO_NATIVE=1), and with every other
instruction set the extension supports on this CPU (SDIM_NATIVE_ISA), the last ones at the
dimensions of `--isa-q` only. It exits with status 1 if any mode fails. CI runs it on every
platform, so every output must be the same on Linux, Windows and macOS.

`--chains` turns on the optional sampler streams (the variables in CHAIN_SWITCHES). They draw other
seeded rows, so with it `--check` replaces the values of the keys in fingerprints-chains.json before
it compares, and `--write` writes only the keys whose values differ from fingerprints.json. Every
key that is not in fingerprints-chains.json must keep its value with the switches on:
    python benchmarks/fingerprints.py --check --chains --all-modes
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import subprocess
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "compare"))
sys.path.insert(0, os.path.join(HERE, "compare", "adapters"))

from circuits import Spec, build  # noqa: E402
from sdim_adapter import to_sdim  # noqa: E402

DEFAULT_PATH = os.path.join(HERE, "fingerprints.json")
CHAINS_PATH = os.path.join(HERE, "fingerprints-chains.json")
# The variables that turn on the optional sampler streams. sdim reads each when it first loads the
# module of that stream, after main has set them.
CHAIN_SWITCHES = ("SDIM_FRAME_CHAIN", "SDIM_DEM_CHAIN")
QS = (2, 3, 5, 7, 65537, 1000003, 2147483629)
SEED = 20261211
FRAME_SHOTS = 400
SIMULATE_SHOTS = 40
TABLEAU_SHOTS = 3
DEM_SHOTS = 2000
DECODE_SHOTS = 200
MAGIC_SHOTS = 2000

# The comparison circuits: every code family at a small distance, with the harness's noise models.
SPECS = (
    dict(family="repetition", L=5, noise="dep", p=0.01),
    dict(family="repetition", L=3, noise="biased", p=0.02),
    dict(family="surface", L=3, rotated=True, noise="dep", p=0.01),
    dict(family="surface", L=3, rotated=True, noise="dep1", p=0.01),
    dict(family="surface", L=3, rotated=True, noise="biased", p=0.01),
    dict(family="surface", L=3, rotated=False, noise="dep", p=0.01),
)


# A directory to write the hashed values into (--dump), or None.
DUMP_DIR = None


def record(out: dict, key: str, value) -> None:
    """out[key] = digest(value), and with --dump the value itself into DUMP_DIR, readable."""
    out[key] = digest(value)
    if DUMP_DIR is not None:
        path = os.path.join(DUMP_DIR, key.replace("/", "__") + ".txt")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            _write_readable(f, value)


def _write_readable(f, value) -> None:
    """A text form of a hashed value that shows every bit: floats as float.hex."""
    if isinstance(value, _ListRepr):
        f.writelines(value.chunks())
    elif isinstance(value, np.ndarray):
        f.write(f"{value.dtype} {value.shape}\n")
        if value.dtype.kind == "f":
            for i, x in enumerate(value.ravel()):
                if i:
                    f.write("\n")
                f.write(float(x).hex())
        else:
            f.write(np.array2string(value, threshold=10 ** 9))
    elif isinstance(value, (tuple, list)):
        for i, v in enumerate(value):
            if i:
                f.write("\n--\n")
            _write_readable(f, v)
    else:
        f.write(str(value))


def digest(value) -> str:
    """SHA-256 of an array (dtype, shape and bytes), a string, or a tuple of them."""
    h = hashlib.sha256()
    _feed(h, value)
    return h.hexdigest()


def _feed(h, value) -> None:
    if isinstance(value, np.ndarray):
        a = np.ascontiguousarray(value)
        h.update(f"array|{a.dtype.str}|{a.shape}|".encode())
        h.update(a)
    elif isinstance(value, _ListRepr):
        h.update(b"str|")
        for chunk in value.chunks():
            h.update(chunk.encode())
    elif isinstance(value, str):
        h.update(b"str|")
        h.update(value.encode())
    elif isinstance(value, (bytes, bytearray)):
        h.update(b"bytes|")
        h.update(bytes(value))
    elif isinstance(value, (tuple, list)):
        h.update(f"seq|{len(value)}|".encode())
        for item in value:
            _feed(h, item)
    elif value is None or isinstance(value, (bool, int, float, np.integer)):
        h.update(f"scalar|{value!r}|".encode())
    else:
        raise TypeError(f"cannot fingerprint {type(value).__name__}")


class _ListRepr:
    """The usual repr of a list, without building a second copy of a multi-million-line DEM."""

    def __init__(self, items):
        self.items = items

    def chunks(self):
        items = map(repr, self.items())
        separator = ""
        yield "["
        while chunk := list(itertools.islice(items, 4096)):
            yield separator + ", ".join(chunk)
            separator = ", "
        yield "]"


def line_model(model) -> tuple:
    """
    A line model (`to_lines` or `to_generator_lines` output) as hashable parts: the probabilities
    as exact float64 bytes, then the generators, sources, approximate flag and line_mechanism.
    """
    mechs = model.mechanisms
    probabilities = np.fromiter((m.probability for m in mechs), dtype=np.float64, count=len(mechs))
    generators = _ListRepr(lambda: ([sorted((int(t), int(v)) for t, v in g.items()) for g in m.generators]
                                    for m in mechs))
    sources = _ListRepr(lambda: (m.source for m in mechs))
    line_mechanism = getattr(model, "line_mechanism", None)
    return (probabilities, generators, sources, repr(bool(model.approximate)),
            repr(None if line_mechanism is None else [int(i) for i in line_mechanism]))


class _Packed(_ListRepr):
    """The repr of a long list, taken a piece at a time and held compressed."""

    def __init__(self):
        self.pieces = []

    def extend(self, values) -> None:
        text = ", ".join(map(repr, values))
        if text:
            self.pieces.append(zlib.compress(text.encode(), 1))

    def chunks(self):
        yield "["
        for i, piece in enumerate(self.pieces):
            yield (", " if i else "") + zlib.decompress(piece).decode()
        yield "]"


def to_lines_model(dem) -> tuple:
    """
    `line_model(dem.to_lines(approximate=True))` without holding every line at once.

    At q = 65537 a small circuit has over five million lines, and as objects they take gigabytes.
    `to_lines` builds them a batch at a time from flat arrays (`_unpack_line_batches`), so this
    takes its batches one by one, keeps their parts and lets the objects go. The parts, and so
    the digest, are those of the whole model. A model of one batch goes through `to_lines`.
    """
    from sdim import dem as sdim_dem

    d, has_tables, mechs, pls = dem._line_inputs(10 ** 6, True)
    expanded = sdim_dem._expanded_lines(mechs, d)
    group = None if expanded is None else sdim_dem._line_groups(*expanded[1:])
    if group is None or len(group) <= sdim_dem._LINE_BATCH:
        return line_model(dem.to_lines(approximate=True))
    batches = sdim_dem._pack_line_batches(group, expanded[0], *expanded[1:])
    del expanded, group
    probabilities, generators, sources = [], _Packed(), _Packed()
    batches.reverse()
    while batches:
        lines = sdim_dem._unpack_line_batches([batches.pop()], mechs, pls)
        probabilities.append(np.fromiter((m.probability for m in lines), dtype=np.float64, count=len(lines)))
        generators.extend([sorted((int(t), int(v)) for t, v in g.items()) for g in m.generators] for m in lines)
        sources.extend(m.source for m in lines)
    return (np.concatenate(probabilities), generators, sources,
            repr(bool(dem.approximate) or has_tables), repr(None))


def _reason(error: BaseException) -> str:
    if isinstance(error, MemoryError):
        raise error  # resource exhaustion is not a fingerprint of a product refusal
    lines = str(error).strip().splitlines()
    return f"skip: {type(error).__name__}: {lines[0] if lines else ''}"


def _seed(offset: int = 0) -> None:
    random.seed(SEED + offset)
    np.random.seed((SEED + offset) % 2 ** 32)


def _measurement_values(results) -> tuple:
    """Values and deterministic flags of the 3D list `Program.simulate` returns."""
    values, flags = [], []

    def walk(x):
        if isinstance(x, list):
            for y in x:
                walk(y)
        else:
            values.append(int(x.measurement_value))
            flags.append(bool(x.deterministic))

    walk(results)
    return np.array(values, dtype=np.int64), np.array(flags, dtype=np.bool_)


def _decoder_names() -> list[str]:
    from shepherd.decoder import Decoder
    return Decoder.available()


def circuit_fingerprints(circuit, out: dict, prefix: str, *, decode_shots: int = DECODE_SHOTS) -> None:
    """Adds the fingerprints of one sdim circuit to `out`, under keys that start with `prefix`."""
    from sdim import Program
    from sdim.dem import DetectorErrorModel
    from shepherd.decoder import Decoder
    from shepherd.task import Task

    def put(name, fn):
        try:
            record(out, f"{prefix}/{name}", fn())
        except Exception as error:  # a refusal is part of the behaviour that is fingerprinted
            out[f"{prefix}/{name}"] = _reason(error)

    put("circuit_text", lambda: str(circuit))

    # Frame sampler.
    def frame(dtype, **settings):
        _seed(1)
        return Program(circuit).sample_detectors(FRAME_SHOTS, dtype=dtype, **settings)

    put("frame/detectors_observables", lambda: frame(np.int64))
    put("frame/detectors_observables_auto", lambda: frame("auto"))
    put("frame/method_dem", lambda: frame("auto", method="dem"))
    if circuit.dimension == 2:
        put("frame/bit_packed", lambda: frame("auto", bit_packed=True))

    def measurements():
        _seed(2)
        return Program(circuit).sample_measurements(FRAME_SHOTS)

    put("frame/measurements", measurements)

    def simulate():
        _seed(3)
        meas, dets = Program(circuit).simulate(shots=SIMULATE_SHOTS, raw_detector_output=True)
        return (*_measurement_values(meas), *dets)

    put("frame/simulate", simulate)

    # Tableau runs.
    def tableau():
        _seed(4)
        return _measurement_values(Program(circuit).simulate(shots=TABLEAU_SHOTS, force_tableau=True))

    put("tableau/simulate", tableau)

    # DEM text and DEM sampler.
    try:
        dem = DetectorErrorModel.from_circuit(circuit)
    except Exception as error:
        out[f"{prefix}/dem/text"] = _reason(error)
        return
    put("dem/text", lambda: str(dem))
    put("dem/sample", lambda: dem.compile_sampler(SEED).sample(DEM_SHOTS))
    put("dem/sample_auto", lambda: dem.compile_sampler(SEED, dtype="auto").sample(DEM_SHOTS))
    put("dem/sample_fired", lambda: tuple(dem.compile_sampler(SEED + 1).sample(DEM_SHOTS, return_fired=True)))
    put("dem/sample_sparse", lambda: tuple(dem.compile_sampler(SEED + 2).sample_sparse(DEM_SHOTS)))
    put("dem/dem_sample", lambda: dem.sample(DEM_SHOTS, seed=SEED + 3))
    put("dem/sample_fast", lambda: dem.sample(DEM_SHOTS, seed=SEED, fast=True, dtype="auto"))
    if circuit.dimension == 2:
        put("dem/sample_bit_packed", lambda: dem.sample(DEM_SHOTS, seed=SEED, bit_packed=True))
        put("dem/sample_fast_bit_packed", lambda: dem.sample(DEM_SHOTS, seed=SEED, fast=True, bit_packed=True))
    put("dem/to_lines", lambda: to_lines_model(dem))
    put("dem/to_generator_lines", lambda: line_model(dem.to_generator_lines(approximate=True)))

    # Decoders and task ids.
    sampler = dem.compile_sampler(SEED + 4)
    dets, obs, fired = sampler.sample(decode_shots, return_fired=True)
    for name in _decoder_names():
        def predictions(name=name):
            compiled = Decoder.create(name).compile_decoder_for_dem(dem)
            if getattr(compiled, "needs_fired", False):
                return np.asarray(compiled.decode_shots_fired(dets, fired, sampler))
            return np.asarray(compiled.decode_shots(dets))

        put(f"decoder/{name}", predictions)
        if name == "pymatching" and circuit.dimension == 2:
            put("decoder/pymatching_fast",
                lambda: Decoder.create("pymatching", fast=True).compile_decoder_for_dem(dem).decode_shots(dets))
        put(f"task_id/{name}",
            lambda name=name: Task(circuit, name, json_metadata={"q": circuit.dimension},
                                   detector_error_model=dem).strong_id())


def shepherd_fingerprints(q: int, out: dict) -> None:
    """DEM text and task ids of shepherd's own memory circuits at dimension q."""
    from shepherd.codes.css import repetition_code, surface_code
    from shepherd.noise_model import NoiseModel
    from shepherd.study import Study

    for label, codes in (("repetition_L3", lambda: [repetition_code(3, q)]),
                         ("surface_L3", lambda: [surface_code(3, q)])):
        prefix = f"q={q}/shepherd/{label}"
        try:
            study = Study(name="fingerprint", description="", experiment="ler",
                          experiment_params={"rounds": 2}, codes=codes,
                          noise=lambda q, p: NoiseModel.circuit_level(q, p), ps=[0.01],
                          decoders=tuple(_decoder_names()))
            points = study.points()
        except Exception as error:
            out[f"{prefix}/points"] = _reason(error)
            continue
        record(out, f"{prefix}/circuit_text", str(points[0].task.circuit))
        record(out, f"{prefix}/dem/text", str(points[0].task.dem()))
        for key, parts in (("to_lines", to_lines_model),
                           ("to_generator_lines",
                            lambda dem: line_model(dem.to_generator_lines(approximate=True)))):
            try:
                record(out, f"{prefix}/dem/{key}", parts(points[0].task.dem()))
            except Exception as error:
                out[f"{prefix}/dem/{key}"] = _reason(error)
        for pt in points:
            try:
                record(out, f"{prefix}/task_id/{pt.task.decoder}", pt.task.strong_id())
            except Exception as error:
                out[f"{prefix}/task_id/{pt.task.decoder}"] = _reason(error)

    if q == 2:
        # Unlike the comparison harness's rotated memory, this model actually separates the
        # tie-breaking settings on this seed (six of the 4096 shots with PyMatching 2.4).
        from sdim.dem import DetectorErrorModel
        from shepherd.benchmarking.ler import LogicalErrorRate
        from shepherd.decoder import Decoder

        circuit = NoiseModel.circuit_level(q, 0.03, two_qudit="N2").apply(
            LogicalErrorRate(q, rounds=3).build(surface_code(4, q)))
        dem = DetectorErrorModel.from_circuit(circuit)
        detections, _ = dem.sample(4096, seed=SEED + 4)
        for name, options in (("pymatching", {}), ("pymatching_fast", {"fast": True})):
            key = f"q=2/shepherd/surface_L4_ties/decoder/{name}"
            try:
                decoder = Decoder.create("pymatching", **options).compile_decoder_for_dem(dem)
                record(out, key, decoder.decode_shots(detections))
            except Exception as error:
                out[key] = _reason(error)


def _magic_circuit(q: int, ops, num_qudits: int, detectors, observables=(), p: float = 0.02):
    """
    An sdim circuit with T gates from a list of (gate, qudits...) tuples, with noise.

    Every unitary gate is followed by depolarizing noise (N1 "d") at rate p on its qudits, every
    measurement is preceded by a shift (N1 "f") at rate p, and every RESET is followed by one.
    `detectors` and `observables` are dicts {record index: coefficient}, where records count the
    M and M_X gates from 0, added after the last measurement.
    """
    from sdim import Circuit
    c = Circuit(num_qudits, q)
    records = 0
    for gate, *targets in ops:
        if gate in ("M", "M_X"):
            c.add_gate("N1", targets[0], noise_channel="f", prob=p)
            c.add_gate(gate, targets[0])
            records += 1
        elif gate == "RESET":
            c.add_gate(gate, targets[0])
            c.add_gate("N1", targets[0], noise_channel="f", prob=p)
        else:
            c.add_gate(gate, *targets)
            for t in targets:
                c.add_gate("N1", t, noise_channel="d", prob=p)

    def expression(terms):
        return " + ".join(f"{k % q}*rec[{r - records}]" for r, k in sorted(terms.items()))

    for terms in detectors:
        c.add_gate("DETECTOR", expr=expression(terms))
    for terms in observables:
        c.add_gate("LOGICAL_OBSERVABLE", expr=expression(terms))
    return c


def _ch_rounds(q: int, p: float = 0.02):
    """
    Three CH checks of qudit 0, prepared in T_Y |0> by `TPP Y0`, each from a fresh control in |+>
    read with M_X, with noise before and after every CH, then `TPP_INV Y0` and M (section 16.4 of
    `MAGIC.md`).
    """
    from sdim import Circuit
    c = Circuit(4, q)
    c.add_gate("TPP", "Y0")
    for check in (1, 2, 3):
        c.add_gate("H", check)
        c.add_gate("N1", [0, check], prob=p)
        c.add_gate("CH", check, 0)
        c.add_gate("N1", 0, prob=p)
        c.add_gate("M_X", check)
        c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("TPP_INV", "Y0")
    c.add_gate("M", 0)
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


def _tpp_spp(q: int, p: float = 0.02):
    """
    A TPP pair about a product with a general factor around an SPP pair, with noise inside both
    pairs, on |+, 0, 0>, then H_INV on qudit 0 and M on every qudit (sections 16.5 and 16.6).
    """
    from sdim import Circuit
    product = "X0*Z1*Y2" if q == 2 else "X0*Z1^2*Y2"
    rotation = "X0*Z2" if q == 2 else "X0^2*Z0*X2"
    c = Circuit(3, q)
    c.add_gate("H", 0)
    c.add_gate("TPP", product)
    c.add_gate("N1", 1, prob=p)
    c.add_gate("SPP", rotation)
    c.add_gate("N1", 2, prob=p)
    c.add_gate("SPP_INV", rotation)
    c.add_gate("TPP_INV", product)
    c.add_gate("H_INV", 0)
    c.add_gate("M", [0, 1, 2])
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("DETECTOR", expr="rec[1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[2]")
    return c


def magic_circuits(q: int) -> dict:
    """Noisy circuits with T gates that `sdim.magic` accepts at q = 2 and at an odd prime q, by name."""
    # The analysis example of docs/t-gates.md (once in the README): two qudits, T gates on qudit 0
    # before and after a CNOT.
    readme = [("H", 0), ("H", 1), ("T", 0), ("T_INV", 0), ("CNOT", 1, 0), ("T", 0), ("M_X", 1),
              ("T_INV", 0), ("M_X", 0)]
    # A two-qudit magic state protocol: qudits 0 and 1 hold (T x T) sum_k |kk>, ancilla 2 measures
    # (T X T^dag) x (T X T^dag) in X, ancilla 3 measures Z_0 Z_1^-1, and the observable is
    # X_0 X_1 after the inverse of the logical T.
    protocol = [("H", 0), ("CNOT", 0, 1), ("H", 2), ("T", 0), ("T", 1), ("T_INV", 0), ("T_INV", 1),
                ("CNOT", 2, 0), ("CNOT", 2, 1), ("M_X", 2), ("T", 0), ("T", 1), ("CNOT", 0, 3),
                ("CNOT_INV", 1, 3), ("M", 3), ("T_INV", 0), ("T_INV", 1), ("M_X", 0), ("M_X", 1)]
    # An X-basis repetition memory of 3 data qudits and 5 rounds with a T layer after round 2. The
    # T layer makes the X checks random, so the detectors read single records before it and
    # compare consecutive rounds after its first round.
    data, anc, rounds = [0, 1, 2], [3, 4], 5
    memory = [("H", d) for d in data]
    for r in range(rounds):
        for i, a in enumerate(anc):
            memory += [("H", a), ("CNOT", a, i), ("CNOT_INV", a, i + 1), ("M_X", a), ("RESET", a)]
        if r == 1:
            memory += [("T", d) for d in data]
    memory += [("M_X", d) for d in data]
    # The ancilla readouts are records 2r and 2r + 1 of round r.
    memory_detectors = [{2 * r + i: 1} for r in range(2) for i in range(2)]
    memory_detectors += [{2 * r + i: 1, 2 * (r - 1) + i: -1} for r in range(3, rounds) for i in range(2)]
    return {
        "readme": _magic_circuit(q, readme, 2, [{0: 1}, {1: 1}]),
        "protocol": _magic_circuit(q, protocol, 4, [{0: 1}, {1: 1}], [{2: 1, 3: 1}]),
        "x_memory": _magic_circuit(q, memory, 5, memory_detectors),
        "ch_rounds": _ch_rounds(q),
        "tpp_spp": _tpp_spp(q),
    }


def magic_fingerprints(q: int, out: dict) -> None:
    """The magic DEM text, sampler output and task ids of the circuits with T gates at q = 2 and odd q."""
    from shepherd.task import Task
    from sdim.magic import compile_sampler, to_dem

    for name, circuit in magic_circuits(q).items():
        prefix = f"q={q}/magic/{name}"

        def put(key, fn):
            try:
                record(out, f"{prefix}/{key}", fn())
            except Exception as error:  # a refusal is part of the behaviour that is fingerprinted
                out[f"{prefix}/{key}"] = _reason(error)

        put("circuit_text", lambda: str(circuit))
        put("dem/text", lambda: str(to_dem(circuit)))
        put("dem/to_generator_lines", lambda: line_model(to_dem(circuit).to_generator_lines(approximate=True)))
        put("sample", lambda: tuple(compile_sampler(circuit, seed=SEED).sample(MAGIC_SHOTS)))
        put("sample_auto", lambda: tuple(compile_sampler(circuit, seed=SEED + 1, dtype="auto").sample(MAGIC_SHOTS)))
        dem = to_dem(circuit)
        for decoder in _decoder_names():
            put(f"task_id/{decoder}",
                lambda decoder=decoder: Task(circuit, decoder, json_metadata={"q": q},
                                             detector_error_model=dem).strong_id())
        for decoder in ("union_find", "pymatching"):
            put(f"task_id_exact/{decoder}",
                lambda decoder=decoder: Task(circuit, decoder, json_metadata={"q": q}, detector_error_model=dem,
                                             correction="exact").strong_id())


# ------------------------------------------------------------------------------- the parity features
# Keys of the features of the xtim parity work, under q=<q>/parity/. Every value is integers or exact
# text, so the digests are the same on every platform, backend and instruction set.
#
# The features that landed after the first keys have their own function, parity_feature_fingerprints:
# Pauli feedback, merging and its refusals, output fidelity, decisions, the decoder in the loop, xdem
# files and the command line, then the decisions of output shots and the phase of the optimal
# corrected readout (at q = 2 and odd q). The xdem keys hold the text and the laws, not samples. Add
# the keys of what lands next there once it is on the release branch.

PARITY_QS = (2, 3, 5, 2147483629)
PARITY_ROWS = 2000

# A Stim text with every instruction that sdim.stim_io.from_stim takes at q = 2, without its
# one- and two-qubit Clifford gates, which _stim_parity_text adds from the reader's own tables.
_STIM_PARITY_LINES = [
    "QUBIT_COORDS(0, 0) 0", "QUBIT_COORDS(1, 0) 1", "QUBIT_COORDS(2, 0.5) 2",
    "T 0", "T_DAG 1", "CS 0 1", "CS_DAG 1 2", "CCZ 0 1 2", "CH 0 1",
    "TPP X0*!Y1*Z2", "TPP_DAG Z0*X1", "SPP X0*Y1", "SPP_DAG !Z0*Z2",
    "X_ERROR(0.01) 0", "Y_ERROR(0.02) 1", "Z_ERROR(0.03) 2", "DEPOLARIZE1(0.01) 0 1", "DEPOLARIZE2(0.02) 0 1",
    "PAULI_CHANNEL_1(0.01, 0.02, 0.03) 2", "PAULI_CHANNEL_2(" + ", ".join(["0.001"] * 15) + ") 0 1",
    "E(0.01) X0 Y1 Z2", "E(0.01) X0", "ELSE_CORRELATED_ERROR(0.02) Z1", "I_ERROR(0.01) 0", "TICK",
    "M 0", "M !1", "MX 2", "MY 0", "M(0.01) 1", "MR 0", "MRX 1", "MRY 2", "R 0", "RX 1", "RY 2",
    "MPP X0*Z1 Y2", "MXX 0 1", "MYY 1 2", "MZZ 0 2", "MPAD 0 1",
    "CX rec[-1] 2", "CZ rec[-2] 1", "CY rec[-3] 0",
    "DETECTOR(0, 1) rec[-1]", "SHIFT_COORDS(0, 1)", "OBSERVABLE_INCLUDE(0) rec[-2]",
    "REPEAT 2 {", "H 0", "M 0", "DETECTOR rec[-1]", "}", "OUTPUT_QUBITS out 0 1", "DECISION(0) rec[-1]",
]


def _stim_parity_text() -> str:
    from sdim.stim_io import ONE_QUBIT, TWO_QUBIT
    gates = [f"{g} 0" for g in sorted(ONE_QUBIT)] + [f"{g} 0 1" for g in sorted(TWO_QUBIT)]
    return "\n".join(_STIM_PARITY_LINES[:3] + gates + _STIM_PARITY_LINES[3:]) + "\n"


def parity_gate_circuit(q: int, p: float = 0.02):
    """
    A noisy circuit with CS, CS_INV, CCZ, CH, TPP, TPP_INV, SPP and SPP_INV that `sdim.magic` accepts
    at every prime q. Each gate acts on a state that it leaves as it is, or is undone, with noise
    between, and every qudit is read:

    - qudits 0, 1, 2: CCZ on |0, 0, +>;
    - qudits 3, 4: CS and CS_INV on |+, +>;
    - qudit 5 in T_Y |0> (`TPP Y5`) checked by `CH 6 5` from qudit 6 in |+>, then `TPP_INV Y5`;
    - qudits 7, 8, 9: a TPP pair about a product with a general factor around an SPP pair.
    """
    from sdim import Circuit
    product = "X7*Z8*Y9" if q == 2 else "X7^2*Z7*Z8^-1*Y9^2"
    rotation = "X7*Z9" if q == 2 else "X7^2*Z7*X9"
    c = Circuit(10, q)
    c.add_gate("H", 2)
    c.add_gate("N1", [0, 1, 2], prob=p)
    c.add_gate("CCZ", [0, 1, 2])
    c.add_gate("H", [3, 4])
    c.add_gate("CS", 3, 4)
    c.add_gate("N1", [3, 4], prob=p)
    c.add_gate("CS_INV", 3, 4)
    c.add_gate("H_INV", [3, 4])
    c.add_gate("TPP", "Y5")
    c.add_gate("H", 6)
    c.add_gate("N1", [5, 6], prob=p)
    c.add_gate("CH", 6, 5)
    c.add_gate("N1", 5, prob=p)
    c.add_gate("M_X", 6)
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("TPP_INV", "Y5")
    c.add_gate("H", 7)
    c.add_gate("TPP", product)
    c.add_gate("N1", 8, prob=p)
    c.add_gate("SPP", rotation)
    c.add_gate("N1", 9, prob=p)
    c.add_gate("SPP_INV", rotation)
    c.add_gate("TPP_INV", product)
    c.add_gate("H_INV", 7)
    for qudit, gate in ((0, "M"), (1, "M"), (2, "M_X"), (3, "M"), (4, "M"), (5, "M"), (7, "M"), (8, "M"), (9, "M")):
        c.add_gate(gate, qudit)
        c.add_gate("LOGICAL_OBSERVABLE" if qudit == 9 else "DETECTOR", expr="rec[-1]")
    return c


def _chp_text(circuit) -> str:
    """The circuit file text that `sdim.circuit_io.write_circuit` writes."""
    import tempfile
    from sdim.circuit_io import write_circuit
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "circuit.chp")
        write_circuit(circuit, path)
        with open(path, encoding="utf-8") as f:
            return f.read()


def parity_fingerprints(q: int, out: dict) -> None:
    """The keys of the xtim parity features at q (see the comment above PARITY_QS)."""
    from sdim._magic_gates import DECOMPOSITIONS, decompose
    from sdim.attempts import compile_attempts, sample_until_accept
    from sdim.examples import example_path, example_stages, list_examples, load_example
    from sdim.magic import compile_sampler, to_dem
    from sdim.port import Consume, compile_segment

    def put(key, fn):
        try:
            record(out, f"q={q}/parity/{key}", fn())
        except Exception as error:  # a refusal is part of the behaviour that is fingerprinted
            out[f"q={q}/parity/{key}"] = _reason(error)

    # Every new gate in one circuit.
    circuit = parity_gate_circuit(q)
    put("gates/circuit_text", lambda: str(circuit))
    put("gates/chp_text", lambda: _chp_text(circuit))
    put("gates/dem/text", lambda: str(to_dem(circuit)))
    put("gates/dem/to_generator_lines", lambda: line_model(to_dem(circuit).to_generator_lines(approximate=True)))
    put("gates/sample", lambda: tuple(compile_sampler(circuit, seed=SEED).sample(MAGIC_SHOTS)))
    put("gates/sample_auto", lambda: tuple(compile_sampler(circuit, seed=SEED + 1, dtype="auto").sample(MAGIC_SHOTS)))

    # The decomposition of every gate that sdim.magic decomposes.
    product = "X0*!Y1*Z2" if q == 2 else "X0^2*Z0*Y1^2*Z2^-1"
    qudits = {"CS": (0, 1), "CS_INV": (1, 0), "CCZ": (2, 0, 1), "CH": (1, 0)}
    for name in sorted(DECOMPOSITIONS):
        params = {"pauli": product} if name in ("TPP", "TPP_INV", "SPP", "SPP_INV") else {}
        put(f"decompose/{name}", lambda name=name, params=params: repr(decompose(name, qudits.get(name, ()), params, q)))

    # sdim.attempts on the encoded magic state (its Clifford twin at q = 2), and the segment port.
    name = "encoded_magic_state_clifford" if q == 2 else "encoded_magic_state"
    example = load_example(name, dimension=q)

    def attempts():
        program = compile_attempts(example, example_stages(example), p_factor=10)
        result = sample_until_accept(program, PARITY_ROWS, 3, min_round="auto")
        return result.attempts, result.aborts, repr((int(result.drawn), int(result.calls))), repr(program.harmless)

    put(f"attempts/{name}", attempts)
    consume = Consume(detectors=True, observables=True, groups=True)

    def port():
        result = compile_segment(load_example("magic_state_verification", dimension=q), consume).run(PARITY_ROWS, seed=1)
        return result.detectors, result.observables, result.group_id, tuple(result.group_keys)

    put("port/magic_state_verification", port)

    # The bundled examples: each file once (under q = 2), and each circuit at q.
    for example_name in list_examples():
        if q == 2:
            put(f"examples/{example_name}/file", lambda example_name=example_name: open(example_path(example_name), "rb").read())
        put(f"examples/{example_name}/circuit_text", lambda example_name=example_name: str(load_example(example_name, dimension=q)))

    # The Stim reader and writer at q = 2.
    if q == 2:
        from sdim.stim_io import from_stim, to_stim
        text = _stim_parity_text()
        put("stim/from_stim", lambda: str(from_stim(text)))
        put("stim/info", lambda: repr(from_stim(text, return_info=True)[1]))
        put("stim/to_stim", lambda: to_stim(from_stim(text)))
        put("stim/round_trip", lambda: str(from_stim(to_stim(from_stim(text)))))


FEATURE_QS = (2, 3, 5, 2147483629)

# Stim texts at q = 2 for the xdem writer and the command line: three rounds of H cultivation (the
# protocol of xtim's ch_cultivation example) and a TPP with negated factors between noisy layers.
_XDEM_TEXTS = {
    "h_cultivation": "H 0\nT 0\nH 0\nS 0\nH 0\n" + "".join(
        f"H {r}\nX_ERROR(0.03) 0 {r}\nZ_ERROR(0.02) 0\nCH {r} 0\nMX {r}\nDETECTOR rec[-1]\n" for r in (1, 2, 3)),
    "tpp": ("RX 0\nRY 1\nR 2\nRX 3\nDEPOLARIZE1(0.04) 0 1 2 3\nTPP !X0*Y1*Z2\nX_ERROR(0.03) 0 1 2 3\n"
            "MX 0\nMY 1\nM 2\nMX 3\nDETECTOR rec[-4]\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"),
}


def _record(name: str, record: int, records: int) -> str:
    """How the feedback tests write a record: by its offset when it is odd, by its index when it is even."""
    return f"rec[{record - records}]" if record % 2 else f"rec[{record}]"


def _feedback(q: int, kind: str, power: int) -> str:
    return {"X": "CNOT", "Z": "CZ"}[kind] + ("_INV" if power % q == q - 1 else "")


def _active_reset(q: int):
    """The circuit `active_reset` of tests/test_magic_feedback.py: X feedback reaches a T gate."""
    from sdim import Circuit
    c = Circuit(2, q)
    c.add_gate("H", 0)
    c.add_gate("H", 1)
    c.add_gate("N1", [0, 1], prob=0.01)
    c.add_gate("M", 0)
    c.add_gate(_feedback(q, "X", q - 1), _record("X", 0, 1), 0)
    c.add_gate("N1", [0], prob=0.01)
    c.add_gate("T", 0)
    c.add_gate("N1", [0], prob=0.01)
    c.add_gate("H", 0)
    c.add_gate("N1", [0, 1], prob=0.01)
    c.add_gate("M", 1)
    c.add_gate("T", 0)
    c.add_gate(_feedback(q, "Z", 1), _record("Z", 1, 2), 0)
    c.add_gate("T_INV", 0)
    c.add_gate("N1", [0], prob=0.01)
    c.add_gate("M_X", 0)
    c.add_gate("DETECTOR", expr=f"rec[2] + {q - 1}*rec[1]")
    return c


def _teleport(q: int):
    """The circuit `teleport` of tests/test_magic_feedback.py: T|+> teleported with X and Z feedback."""
    from sdim import Circuit
    c = Circuit(3, q)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    c.add_gate("H", 1)
    c.add_gate("CNOT", 1, 2)
    c.add_gate("N1", [0, 1, 2], prob=0.01)
    c.add_gate("CNOT_INV", 0, 1)
    c.add_gate("H", 0)
    c.add_gate("N1", [0, 1], prob=0.01)
    c.add_gate("M", 0)
    c.add_gate("M", 1)
    c.add_gate(_feedback(q, "X", q - 1), _record("X", 1, 2), 2)
    c.add_gate("N1", [2], prob=0.01)
    c.add_gate(_feedback(q, "Z", q - 1), _record("Z", 0, 2), 2)
    c.add_gate("N1", [2], prob=0.01)
    c.add_gate("T_INV", 2)
    c.add_gate("M_X", 2)
    c.add_gate("DETECTOR", expr="rec[2]")
    return c


def _merge_build(q: int, ops, noise_after=(), channel="d"):
    """The `build` of tests/test_magic_merge.py on one qudit with detector rec[0]."""
    from sdim import Circuit
    c = Circuit(1, q)
    if -1 in noise_after:
        c.add_gate("N1", [0], prob=0.01, noise_channel=channel)
    for i, op in enumerate(ops):
        c.add_gate(op[0], *op[1:])
        if i in noise_after and op[0] not in ("M", "M_X"):
            c.add_gate("N1", list(op[1:]), prob=0.01, noise_channel=channel)
    c.add_gate("DETECTOR", expr="1*rec[0]")
    return c


_SECTION_15 = [("H", 0), ("T", 0), ("H", 0), ("T", 0), ("T_INV", 0), ("H_INV", 0), ("T_INV", 0), ("H_INV", 0), ("M", 0)]


def _checked_qudit(q: int, rounds: int):
    """The circuit `checked_qudit` of tests/test_magic_merge.py: blocks that merge, in every check."""
    from sdim import Circuit
    c = Circuit(2, q)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    for r in range(rounds):
        c.add_gate("T_INV", 0)
        for g in ("H", "T", "H_INV", "H", "T_INV", "H_INV"):
            c.add_gate(g, 0)
        c.add_gate("N1", 0, prob=0.01)
        c.add_gate("H", 1)
        c.add_gate("CNOT", 1, 0)
        c.add_gate("T", 0)
        c.add_gate("N1", [0, 1], prob=0.01)
        c.add_gate("M_X", 1)
        c.add_gate("RESET", 1)
        c.add_gate("DETECTOR", expr=f"rec[{r}]")
    c.add_gate("T_INV", 0)
    c.add_gate("M_X", 0)
    c.add_gate("DETECTOR", expr=f"rec[{rounds}]")
    return c


def _ops_circuit(q: int, n: int, ops):
    """The `_circuit` of tests/test_magic_decisions.py."""
    from sdim import Circuit
    c = Circuit(n, q)
    for op in ops:
        if op[0] == "N1":
            c.add_gate("N1", op[1], prob=op[2] if len(op) > 2 else 0.01)
        else:
            c.add_gate(op[0], *op[1:])
    return c


def _decision_cases(q: int) -> dict:
    """`coin_reads_axis` and `phased_coins` of tests/test_magic_decisions.py, with their decisions."""
    coin = _ops_circuit(q, 3, [("H", 0), ("H", 1), ("CNOT", 0, 1), ("T", 0), ("N1", 0, 0.01), ("H", 2), ("CZ", 2, 0),
                               ("T_INV", 0), ("N1", 1, 0.01), ("M_X", 2), ("M_X", 1), ("CNOT", 0, 1), ("M", 1),
                               ("N1", 0, 0.01), ("M_X", 0)])
    phased = _ops_circuit(q, 3, [("H", 0), ("CNOT", 0, 1), ("X", 1), ("X", 1), ("N1", 0), ("T", 0), ("T_INV", 1),
                                 ("H", 2), ("CZ", 2, 0), ("N1", 2), ("M_X", 2), ("N1", 1), ("M_X", 0), ("M_X", 1)])
    return {"coin_reads_axis": (coin, [0, 1, 2, 3]), "phased_coins": (phased, ["rec[1] + rec[2]", 0])}


def _checked_t_state(q: int):
    """Qudit 0 in T|+>, one check of T X T^-1 from an ancilla, noise, and qudit 0 as the output register."""
    from sdim import Circuit
    c = Circuit(2, q)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    c.add_gate("N1", 0, prob=0.02)
    c.add_gate("H", 1)
    c.add_gate("T_INV", 0)
    c.add_gate("CNOT", 1, 0)
    c.add_gate("T", 0)
    c.add_gate("N1", [0, 1], prob=0.02)
    c.add_gate("M_X", 1)
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("OUTPUT_QUBITS", name="out", qudits=[0])
    return c


def _checked_t_state_with_decisions(q: int):
    """The checked T state with a DECISION on the check and one on a fair coin read from a third qudit."""
    from sdim import Circuit
    c = _checked_t_state(q)
    grown = Circuit(3, q)
    grown.operations = list(c.operations)
    grown.add_gate("DECISION", index=0, rec=-1)
    grown.add_gate("H", 2)
    grown.add_gate("N1", 2, prob=0.02)
    grown.add_gate("M", 2)
    grown.add_gate("DECISION", index=1, rec=-1)
    return grown


def _canonical(value) -> str:
    """Nested dicts, lists and integers as text with every dict sorted by key."""
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k!r}: {_canonical(v)}" for k, v in sorted(value.items())) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_canonical(v) for v in value) + "]"
    if isinstance(value, (bool, np.bool_)):
        return repr(bool(value))
    if isinstance(value, (int, np.integer)):
        return repr(int(value))
    if value is None or isinstance(value, str):
        return repr(value)
    raise TypeError(f"not exact: {type(value).__name__}")


def _power_of_q(value: float, q: int) -> tuple:
    """A value 0 or q**-k as the exact pair (numerator, denominator), (0, 1) or (1, q**k)."""
    if value == 0.0:
        return (0, 1)
    k = round(-math.log(value) / math.log(q))
    if float(q) ** -k != value:
        raise ValueError(f"{value!r} is not a power of 1/{q}")
    return (1, q ** k)


def _coset(law) -> str:
    """A CosetLaw as exact text: its offset and basis, sorted."""
    return repr((sorted(law.offset.items()), [sorted(row.items()) for row in law.basis]))


def _refusal(fn) -> str:
    """The code, gates, noise gates and twirl class of the MagicCircuitError that fn raises, as text."""
    from sdim.magic import MagicCircuitError
    try:
        fn()
    except MagicCircuitError as error:
        return repr((error.code, tuple(error.gates), tuple(getattr(error, "noise_gates", ()) or ()),
                     getattr(error, "twirl_class", None)))
    return "accepted"


def parity_feature_fingerprints(q: int, out: dict) -> None:
    """
    The keys of feedback, merging and its refusals, output fidelity, decisions, the decoder in the
    loop, xdem files and the command line, under q=<q>/parity/. Every value is integers or exact text.
    """
    from sdim import magic

    def put(key, fn):
        try:
            record(out, f"q={q}/parity/{key}", fn())
        except Exception as error:  # a refusal is part of the behaviour that is fingerprinted
            out[f"q={q}/parity/{key}"] = _reason(error)

    def model_keys(prefix, circuit, shots=MAGIC_SHOTS, seed=SEED):
        put(f"{prefix}/analysis", lambda: (magic.analyze(circuit).reference,
                                           repr((magic.analyze(circuit).num_axes, magic.analyze(circuit).merged_gates))))
        put(f"{prefix}/sample", lambda: tuple(magic.compile_sampler(circuit, seed=seed).sample(shots)))

    # (a) Pauli feedback.
    for name, build_feedback in (("active_reset", _active_reset), ("teleport", _teleport)):
        model_keys(f"feedback/{name}", build_feedback(q))

    # (b) Merging, and the refusals of T; H; T and of the circuit of section 15.3 with noise between
    # its merged gates.
    model_keys("merge/section_15", _merge_build(q, _SECTION_15, set(range(-1, 8)) - {3}))
    model_keys("merge/checked_qudit_8", _checked_qudit(q, 8), shots=2000, seed=5)
    if q in (2, 3, 5):
        put("refusal/t_h_t", lambda: _refusal(lambda: magic.analyze(_merge_build(q, [("T", 0), ("H", 0), ("T", 0),
                                                                                      ("M", 0)]))))
        put("refusal/section_15_noise_between",
            lambda: _refusal(lambda: magic.model(_merge_build(q, _SECTION_15, {3}))))

    # (c) Output fidelity on a checked T state.
    if q in (2, 3, 5):
        def fidelity():
            fid = magic.compile_fidelity(_checked_t_state(q))
            shots = fid.sample(2000, seed=1)
            values = repr([_power_of_q(float(v), q) for v in fid.evaluate(shots)])
            outputs = shots.outputs if shots.outputs is not None else np.zeros((0, 0), dtype=np.int64)
            return shots.detectors, shots.observables, outputs, values
        put("fidelity/checked_t_state", fidelity)

        def fidelity_with_decisions():
            fid = magic.compile_fidelity(_checked_t_state_with_decisions(q))
            shots = fid.sample(2000, seed=1)
            values = repr([_power_of_q(float(v), q) for v in fid.evaluate(shots)])
            outputs = shots.outputs if shots.outputs is not None else np.zeros((0, 0), dtype=np.int64)
            return shots.detectors, shots.observables, outputs, shots.decisions, values
        put("fidelity/checked_t_state_decisions", fidelity_with_decisions)

    # (d) Decisions.
    if q != 2:
        for name, (circuit, decisions) in _decision_cases(q).items():
            def decisions_keys(circuit=circuit, decisions=decisions):
                dm = magic.decision_model(circuit, decisions)
                return (_coset(dm.law()),) + tuple(dm.compile_sampler(seed=SEED).sample(MAGIC_SHOTS))
            put(f"decisions/{name}", decisions_keys)

    # (e) The decoder in the loop, with the fired faults as the hypothesis (the genie).
    if q in (2, 3):
        def loop_keys():
            loop = magic.compile_loop(magic_circuits(q)["protocol"], seed=SEED)
            det, obs, status = loop.sample(2000)
            scores = [repr([_power_of_q(float(v), q) for v in loop.score(status, hypothesis=status.faults,
                                                                          correction=rule)])
                      for rule in ("none", "r2b", "optimal")]
            counters = repr(sorted((k, int(v)) for k, v in loop.counters().items()))
            return (det, obs, *scores, counters)
        put("corrections/protocol_genie", loop_keys)

        def optimal_export():
            loop = magic.compile_loop(magic_circuits(q)["protocol"], seed=SEED)
            _, _, status = loop.sample(2000)
            out_parts = []
            for rule in ("r2b", "optimal"):
                corr = loop.correction(status, hypothesis=status.faults, correction=rule)
                out_parts += [corr.predictions, corr.lossy, corr.outside, corr.applied, _canonical(corr.details)]
            return tuple(out_parts)
        put("corrections/protocol_export", optimal_export)

    # (f) xdem files and (g) the command line, at q = 2.
    if q == 2:
        import contextlib
        import io
        import tempfile
        from sdim.__main__ import main as cli
        from sdim.stim_io import from_stim
        for name, text in _XDEM_TEXTS.items():
            def xdem_keys(text=text):
                model = magic.xdem_from_circuit(from_stim(text))[0]
                written = model.to_text()
                read = magic.read_xdem(written)
                n = read.num_lines
                sets = [[i] for i in range(min(n, 10))] + [[i, (i + 3) % n] for i in range(min(n, 10))] if n else []
                laws = [(np.asarray(read.law(lines).offset, dtype=np.uint8),
                         np.asarray(read.law(lines).coins, dtype=np.uint8)) for lines in sets[:20]]
                return (written, *[part for pair in laws for part in pair])
            put(f"xdem/{name}", xdem_keys)

            def analyze_errors(text=text):
                with tempfile.TemporaryDirectory() as directory:
                    path = os.path.join(directory, "circuit.stim")
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(text)
                    target = os.path.join(directory, "out.dem")
                    with contextlib.redirect_stdout(io.StringIO()):
                        code = cli(["analyze_errors", "--in", path, "--out", target])
                    with open(target, encoding="utf-8") as f:
                        return repr(code), f.read()
            put(f"cli/analyze_errors/{name}", analyze_errors)


def _comparison_case(spec, dump_dir) -> dict:
    global DUMP_DIR
    DUMP_DIR = dump_dir
    out = {}
    circuit_fingerprints(to_sdim(build(spec)), out, f"q={spec.d}/{spec.key()}")
    return out


def fingerprints(qs, log=None) -> dict:
    """Every fingerprint at the dimensions `qs`, as {key: hex digest or skip reason}."""
    out: dict[str, str] = {}
    for q in qs:
        start = time.perf_counter()
        for kw in SPECS:
            spec = Spec(d=q, **kw)
            if 32_768 <= q < 10**6:
                # Large rank-two splits still below to_lines' per-mechanism cap. Do not retain
                # previous cases' JIT or allocator arenas; a worker crash must fail the check.
                import multiprocessing
                from concurrent.futures import ProcessPoolExecutor
                with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
                    out.update(pool.submit(_comparison_case, spec, DUMP_DIR).result())
            else:
                out.update(_comparison_case(spec, DUMP_DIR))
        if q == 2:
            spec = Spec("surface", 4, d=q, rounds=3, p=0.03)
            circuit_fingerprints(to_sdim(build(spec)), out, f"q={q}/{spec.key()}", decode_shots=4096)
        shepherd_fingerprints(q, out)
        if q % 2 == 1 or q == 2:
            magic_fingerprints(q, out)
        if q in PARITY_QS:
            parity_fingerprints(q, out)
        if q in FEATURE_QS:
            parity_feature_fingerprints(q, out)
        if log:
            log(f"q = {q}: {time.perf_counter() - start:.1f} s")
    return dict(sorted(out.items()))


def _commit() -> str:
    try:
        return subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        return ""


def _all_modes(args) -> int:
    """Runs --check in one subprocess per backend and instruction set. Returns 1 if any fails."""
    import os
    try:
        from sdim import _backend
        isas = _backend.native_supported_isas()
        best = _backend.native_isa()
    except ImportError:  # a checkout from before the extension
        isas, best = [], None
    base = [sys.executable, os.path.abspath(__file__), "--quiet", "--check", args.check]
    if args.chains:
        base.append("--chains")
    modes = [("numba", {"SDIM_NO_NATIVE": "1"}, args.q)]
    if best is not None:
        modes.insert(0, (f"native {best}", {"SDIM_NATIVE_ISA": best}, args.q))
        modes += [(f"native {isa}", {"SDIM_NATIVE_ISA": isa}, args.isa_q) for isa in isas if isa != best]
    failed = []
    for k, (name, env, qs) in enumerate(modes):
        print(f"--- {name}, q = {' '.join(map(str, qs))}", flush=True)
        full_env = {k: v for k, v in os.environ.items() if k not in ("SDIM_NO_NATIVE", "SDIM_NATIVE_ISA")}
        dump = ["--dump", args.dump] if args.dump and k == 0 else []
        result = subprocess.run(base + dump + ["--q", *map(str, qs)], env={**full_env, **env})
        if result.returncode != 0:
            failed.append(name)
    print(f"modes: {len(modes)}, failed: {', '.join(failed) if failed else 'none'}", flush=True)
    if failed and args.no_fail:
        print("--no-fail: the mismatches above do not fail this run", flush=True)
        return 0
    return 1 if failed else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--q", type=int, nargs="+", default=list(QS), help="dimensions (default: all)")
    parser.add_argument("--write", nargs="?", const="", metavar="PATH",
                        help=f"write the fingerprints as JSON (default path {DEFAULT_PATH}, or "
                             f"{CHAINS_PATH} with --chains)")
    parser.add_argument("--check", nargs="?", const=DEFAULT_PATH, metavar="PATH",
                        help="compare against a JSON written by --write")
    parser.add_argument("--quiet", action="store_true", help="do not print every fingerprint")
    parser.add_argument("--dump", metavar="DIR",
                        help="also write every hashed value into DIR, one readable file per key (with "
                             "--all-modes, for the first mode only)")
    parser.add_argument("--no-fail", action="store_true",
                        help="report mismatches but exit with status 0 (CI on platforms with open fixes)")
    parser.add_argument("--all-modes", action="store_true",
                        help="run the check once per backend and instruction set (needs --check)")
    parser.add_argument("--chains", action="store_true",
                        help="turn on the optional sampler streams and expect fingerprints-chains.json's values")
    parser.add_argument("--isa-q", type=int, nargs="+", default=[2, 3, 65537, 2147483629],
                        help="dimensions for the extra instruction sets of --all-modes")
    args = parser.parse_args(argv)
    # Without --chains the outputs are those of the default streams, whatever the caller's environment.
    for name in CHAIN_SWITCHES:
        os.environ[name] = "1" if args.chains else "0"
    if args.all_modes:
        if not args.check:
            parser.error("--all-modes needs --check")
        return _all_modes(args)
    if args.dump:
        global DUMP_DIR
        os.makedirs(args.dump, exist_ok=True)
        DUMP_DIR = args.dump

    start = time.perf_counter()
    log = lambda msg: print(msg, file=sys.stderr, flush=True)  # noqa: E731
    found = fingerprints(args.q, log=log)
    log(f"{len(found)} fingerprints in {time.perf_counter() - start:.1f} s")
    if not args.quiet:
        for key, value in found.items():
            print(f"{key}  {value}")

    if args.write is not None:
        args.write = args.write or (CHAINS_PATH if args.chains else DEFAULT_PATH)
        written = found
        if args.chains:
            with open(DEFAULT_PATH) as f:
                default = json.load(f)["fingerprints"]
            written = {k: v for k, v in found.items() if default.get(k) != v}
        import numba
        try:
            from sdim import _backend
            native = _backend.native_isa()
        except ImportError:  # a checkout from before the extension
            native = None
        meta = {"commit": _commit(), "python": sys.version.split()[0], "numpy": np.__version__,
                "numba": numba.__version__, "native": native, "qs": list(args.q)}
        with open(args.write, "w") as f:
            json.dump({"meta": meta, "fingerprints": written}, f, indent=1, sort_keys=True)
            f.write("\n")
        log(f"wrote {args.write}")

    if args.check:
        with open(args.check) as f:
            expected = json.load(f)["fingerprints"]
        if args.chains:
            with open(CHAINS_PATH) as f:
                expected.update(json.load(f)["fingerprints"])
        prefixes = tuple(f"q={q}/" for q in args.q)
        expected = {k: v for k, v in expected.items() if k.startswith(prefixes)}
        changed = sorted(k for k in found.keys() & expected.keys() if found[k] != expected[k])
        missing = sorted(expected.keys() - found.keys())
        extra = sorted(found.keys() - expected.keys())
        for k in changed:
            print(f"CHANGED  {k}\n  expected {expected[k]}\n  found    {found[k]}")
        for k in missing:
            print(f"MISSING  {k}")
        for k in extra:
            print(f"NEW      {k}")
        same = len(found.keys() & expected.keys()) - len(changed)
        print(f"check against {args.check}: {same} equal, {len(changed)} changed, "
              f"{len(missing)} missing, {len(extra)} new")
        if (changed or missing or extra) and args.no_fail:
            print("--no-fail: the mismatches above do not fail this run")
            return 0
        return 1 if changed or missing or extra else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
