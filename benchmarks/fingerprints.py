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
4. The DEM text (`str(DetectorErrorModel.from_circuit(circuit))`).
5. The DEM sampler: `CompiledDemSampler.sample` (int64 and dtype="auto"), its fired lists,
   `sample_sparse`, and `DetectorErrorModel.sample`.
6. The predictions of every shepherd decoder on the DEM sampler's shots. A decoder that refuses
   the circuit is recorded as "skip: <exception type>: <first line of its message>".
7. The `Task.strong_id` of every shepherd decoder name on the circuit.

shepherd's memory circuits (`Study` with the "ler" experiment) add their DEM text and task ids.

Every hash covers the dtype and shape of an array as well as its bytes, so a change of dtype
counts as a change. The random seeds are fixed, so two runs of this script on one checkout print
the same fingerprints.

Usage:
    python benchmarks/fingerprints.py                     # print the fingerprints
    python benchmarks/fingerprints.py --write             # write benchmarks/fingerprints.json
    python benchmarks/fingerprints.py --check             # compare against that file
    python benchmarks/fingerprints.py --check --q 3 65537 # only some dimensions

`--check` exits with status 1 if any fingerprint differs from the file or is missing from it, and
names each one. With `--q`, only the keys of those dimensions are compared.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "compare"))
sys.path.insert(0, os.path.join(HERE, "compare", "adapters"))

from circuits import Spec, build  # noqa: E402
from sdim_adapter import to_sdim  # noqa: E402

DEFAULT_PATH = os.path.join(HERE, "fingerprints.json")
QS = (2, 3, 5, 7, 65537, 1000003, 2147483629)
SEED = 20261211
FRAME_SHOTS = 400
SIMULATE_SHOTS = 40
TABLEAU_SHOTS = 3
DEM_SHOTS = 2000
DECODE_SHOTS = 200

# The comparison circuits: every code family at a small distance, with the harness's noise models.
SPECS = (
    dict(family="repetition", L=5, noise="dep", p=0.01),
    dict(family="repetition", L=3, noise="biased", p=0.02),
    dict(family="surface", L=3, rotated=True, noise="dep", p=0.01),
    dict(family="surface", L=3, rotated=True, noise="dep1", p=0.01),
    dict(family="surface", L=3, rotated=True, noise="biased", p=0.01),
    dict(family="surface", L=3, rotated=False, noise="dep", p=0.01),
)


def digest(value) -> str:
    """SHA-256 of an array (dtype, shape and bytes), a string, or a tuple of them."""
    h = hashlib.sha256()
    _feed(h, value)
    return h.hexdigest()


def _feed(h, value) -> None:
    if isinstance(value, np.ndarray):
        a = np.ascontiguousarray(value)
        h.update(f"array|{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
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


def _reason(error: BaseException) -> str:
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


def circuit_fingerprints(circuit, out: dict, prefix: str) -> None:
    """Adds the fingerprints of one sdim circuit to `out`, under keys that start with `prefix`."""
    from sdim import Program
    from sdim.dem import DetectorErrorModel
    from shepherd.decoder import Decoder
    from shepherd.task import Task

    def put(name, fn):
        try:
            out[f"{prefix}/{name}"] = digest(fn())
        except Exception as error:  # a refusal is part of the behaviour that is fingerprinted
            out[f"{prefix}/{name}"] = _reason(error)

    put("circuit_text", lambda: str(circuit))

    # Frame sampler.
    def frame(dtype):
        _seed(1)
        return Program(circuit).sample_detectors(FRAME_SHOTS, dtype=dtype)

    put("frame/detectors_observables", lambda: frame(np.int64))
    put("frame/detectors_observables_auto", lambda: frame("auto"))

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

    # Decoders and task ids.
    sampler = dem.compile_sampler(SEED + 4)
    dets, obs, fired = sampler.sample(DECODE_SHOTS, return_fired=True)
    for name in _decoder_names():
        def predictions(name=name):
            compiled = Decoder.create(name).compile_decoder_for_dem(dem)
            if getattr(compiled, "needs_fired", False):
                return np.asarray(compiled.decode_shots_fired(dets, fired, sampler))
            return np.asarray(compiled.decode_shots(dets))

        put(f"decoder/{name}", predictions)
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
        out[f"{prefix}/circuit_text"] = digest(str(points[0].task.circuit))
        out[f"{prefix}/dem/text"] = digest(str(points[0].task.dem()))
        for pt in points:
            try:
                out[f"{prefix}/task_id/{pt.task.decoder}"] = digest(pt.task.strong_id())
            except Exception as error:
                out[f"{prefix}/task_id/{pt.task.decoder}"] = _reason(error)


def fingerprints(qs, log=None) -> dict:
    """Every fingerprint at the dimensions `qs`, as {key: hex digest or skip reason}."""
    out: dict[str, str] = {}
    for q in qs:
        start = time.perf_counter()
        for kw in SPECS:
            spec = Spec(d=q, **kw)
            circuit = to_sdim(build(spec))
            circuit_fingerprints(circuit, out, f"q={q}/{spec.key()}")
        shepherd_fingerprints(q, out)
        if log:
            log(f"q = {q}: {time.perf_counter() - start:.1f} s")
    return dict(sorted(out.items()))


def _commit() -> str:
    try:
        return subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        return ""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--q", type=int, nargs="+", default=list(QS), help="dimensions (default: all)")
    parser.add_argument("--write", nargs="?", const=DEFAULT_PATH, metavar="PATH",
                        help=f"write the fingerprints as JSON (default path {DEFAULT_PATH})")
    parser.add_argument("--check", nargs="?", const=DEFAULT_PATH, metavar="PATH",
                        help="compare against a JSON written by --write")
    parser.add_argument("--quiet", action="store_true", help="do not print every fingerprint")
    args = parser.parse_args(argv)

    start = time.perf_counter()
    log = lambda msg: print(msg, file=sys.stderr, flush=True)  # noqa: E731
    found = fingerprints(args.q, log=log)
    log(f"{len(found)} fingerprints in {time.perf_counter() - start:.1f} s")
    if not args.quiet:
        for key, value in found.items():
            print(f"{key}  {value}")

    if args.write:
        import numba
        import sdim
        meta = {"commit": _commit(), "python": sys.version.split()[0], "numpy": np.__version__,
                "numba": numba.__version__, "native": getattr(sdim, "_native_available", False),
                "qs": list(args.q)}
        with open(args.write, "w") as f:
            json.dump({"meta": meta, "fingerprints": found}, f, indent=1, sort_keys=True)
            f.write("\n")
        log(f"wrote {args.write}")

    if args.check:
        with open(args.check) as f:
            expected = json.load(f)["fingerprints"]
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
        return 1 if changed or missing or extra else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
