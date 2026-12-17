"""
Pickle and copy compatibility across versions of sdim and shepherd (WP7 audit, Part B(2)).

    python benchmarks/compat/pickle_compat.py run --env old=/venv-old/bin/python \
        --env new=/venv-new/bin/python [--env ...] --out OUT

Every env builds the same objects (circuits of benchmarks/compat/diff_corpus.py, programs in
several states, tableaux, measurement results, detector error models, DEM samplers, sdim.magic
models and samplers, shepherd decoders and compiled decoders, tasks) and pickles them with
protocols 2 and 5.  Then every env loads every env's pickles and runs a probe on each object (the
same seeded calls, with the values, exceptions and generator states recorded as in diff_corpus).

    probe(load(pickle made by P)) in C  must equal  probe(load(pickle made by C)) in C,
    and that must equal probe(the object itself) in C, unpickled or not.

A pickle that fails to load is reported with its exception ("fails loudly"); one that loads and
then behaves differently is a finding.  Objects whose probe reads a random stream that the
pickle carries (a DEM sampler after some draws) are compared the same way but listed apart: the
old and new DEM streams differ, so an old sampler's state cannot continue the new stream.
copy.copy and copy.deepcopy are probed in each env too, and the original is probed again after
its copy was used, to see that the copy left it alone.  `pickle.dumps` must not move `random` or
NumPy's global generator.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import random
import subprocess
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

CASES = (0, 2, 5, 6, 7, 10, 14, 19, 26, 29, 33, 45)     # diff_corpus specs: every q, mirror/free/magic
PROTOCOLS = (2, 5)


def rep_spec(q, d=3, rounds=2, p=0.02):
    """A distance-d repetition code with fresh ancillas each round: every model of it builds."""
    n = d + rounds * (d - 1)
    ops, rec, previous = [], 0, None
    for r in range(rounds):
        for i in range(d):
            ops.append(("add_gate", "N1", i, None, {"noise_channel": "d", "prob": p}))
        base = d + r * (d - 1)
        current = []
        for i in range(d - 1):
            ops.append(("add_gate", "CNOT", i, base + i, {}))
            ops.append(("add_gate", "CNOT_INV", i + 1, base + i, {}))
            ops.append(("add_gate", "N2", i, base + i, {"prob": p / 2}))
        for i in range(d - 1):
            ops.append(("add_gate", "M", base + i, None, {}))
            current.append(rec)
            rec += 1
        for i in range(d - 1):
            expr = f"rec[{current[i]}]" if previous is None else f"rec[{current[i]}] - rec[{previous[i]}]"
            ops.append(("add_gate", "DETECTOR", None, None, {"expr": expr}))
        previous = current
        ops.append(("add_gate", "TICK", None, None, {}))
    for i in range(d):
        ops.append(("add_gate", "N1", i, None, {"noise_channel": "d", "prob": p}))
    ops.append(("add_gates", "M", list(range(d)), None, {}))
    data = list(range(rec, rec + d))
    for i in range(d - 1):
        ops.append(("add_gate", "DETECTOR", None, None,
                    {"expr": f"rec[{data[i]}] - rec[{data[i + 1]}] - rec[{previous[i]}]"}))
    ops.append(("add_gate", "LOGICAL_OBSERVABLE", None, None, {"expr": f"rec[{data[0]}]"}))
    return {"case": 5000 + q % 1000, "q": q, "n": n, "kind": "rep", "ops": ops}


def objects():
    """name -> zero-argument builder, every one deterministic."""
    import numpy as np  # noqa: F401
    from diff_corpus import QS, build, spec, seed_all
    from sdim import Program
    from sdim.tableau.tableau_prime import ExtendedTableau
    out = {}
    specs = [spec(case) for case in CASES] + [rep_spec(q) for q in QS]
    for s in specs:
        case = s["case"]
        tag = f"c{case}_q{s['q']}_{s['kind']}"

        def circuit(s=s):
            return build(s)

        def circuit_read(s=s):
            c = build(s)
            c.operations
            return c

        out[f"{tag}/circuit_store"] = circuit
        out[f"{tag}/circuit_list"] = circuit_read
        if s["kind"] == "magic":
            def magic_model(s=s):
                from sdim import magic
                return magic.to_dem(build(s))

            def magic_sampler(s=s):
                from sdim import magic
                return magic.compile_sampler(build(s), seed=3)

            out[f"{tag}/magic_dem"] = magic_model
            out[f"{tag}/magic_sampler"] = magic_sampler
            continue

        def program(s=s):
            return Program(build(s))

        def program_simulated(s=s, case=case):
            seed_all(case)
            p = Program(build(s))
            p.simulate()
            return p

        def program_sampled(s=s, case=case):
            seed_all(case + 1)
            p = Program(build(s))
            p.sample_measurements(7)
            return p

        def program_detectors(s=s, case=case):
            seed_all(case + 2)
            p = Program(build(s))
            p.sample_detectors(7)
            p.simulate()
            return p

        def program_tableau_start(s=s):
            c = build(s)
            t = ExtendedTableau(c.num_qudits, c.dimension)
            t.hadamard(0)
            return Program(c, tableau=t)

        def program_appended(s=s, case=case):
            seed_all(case + 3)
            p = Program(build(s))
            p.simulate()
            p.append_circuit(build(s))
            return p

        def results(s=s, case=case):
            seed_all(case + 4)
            return Program(build(s)).simulate()

        def tableau_after(s=s, case=case):
            seed_all(case + 5)
            p = Program(build(s))
            p.simulate()
            return p.stabilizer_tableau

        for name, fn in (("program", program), ("program_simulated", program_simulated),
                         ("program_sampled", program_sampled), ("program_detectors", program_detectors),
                         ("program_tableau_start", program_tableau_start), ("program_appended", program_appended),
                         ("measurement_results", results), ("tableau_after", tableau_after)):
            out[f"{tag}/{name}"] = fn

        def dem(s=s):
            from sdim.dem import DetectorErrorModel
            return DetectorErrorModel.from_circuit(build(s))

        def generator_lines(s=s):
            return dem(s).to_generator_lines(approximate=True)

        def sampler(s=s):
            return dem(s).compile_sampler(seed=5)

        def sampler_used(s=s):
            smp = dem(s).compile_sampler(seed=6)
            smp.sample(9)
            return smp

        def sampler_auto(s=s):
            return dem(s).compile_sampler(seed=7, dtype="auto")

        out[f"{tag}/dem"] = dem
        out[f"{tag}/generator_lines"] = generator_lines
        out[f"{tag}/dem_sampler"] = sampler
        out[f"{tag}/dem_sampler_auto"] = sampler_auto
        out[f"{tag}/dem_sampler_used_stream"] = sampler_used
        if s["q"] <= 7:
            for name in ("union_find", "pymatching", "pymatching_keppens", "trellis", "none", "perfect", "genie"):
                def decoder(name=name):
                    from shepherd.decoder import Decoder
                    return Decoder.create(name)

                def compiled(name=name, s=s):
                    from shepherd.decoder import Decoder
                    return Decoder.create(name).compile_decoder_for_dem(dem(s))

                out[f"decoder/{name}"] = decoder
                out[f"{tag}/compiled_{name}"] = compiled

            def task(s=s):
                from shepherd.task import Task
                return Task(build(s), "union_find", json_metadata={"q": s["q"]}, detector_error_model=dem(s))

            out[f"{tag}/task"] = task
    for n, d in ((3, 2), (2, 3), (2, 5)):
        def ext(n=n, d=d):
            t = ExtendedTableau(n, d)
            t.hadamard(0)
            if n > 1:
                t.cnot(0, 1)
            t.phase(0)
            return t

        def plain(n=n, d=d):
            from sdim import Tableau
            return Tableau(n, d)

        def weyl(n=n, d=d):
            from sdim import WeylTableau
            return WeylTableau(n, d)

        out[f"tableau/extended_n{n}_d{d}"] = ext
        out[f"tableau/plain_n{n}_d{d}"] = plain
        out[f"tableau/weyl_n{n}_d{d}"] = weyl
    return out


def probe(name, obj):
    """Seeded calls on one object: a dict of key -> recorded result (see diff_corpus.run_call)."""
    import numpy as np
    from diff_corpus import run_call
    out, timings = {}, {}
    kind = name.split("/")[-1]
    base = sum(map(ord, name)) * 7919

    def call(key, fn):
        run_call(out, key, fn, base + sum(map(ord, key)), timings)

    call("type", lambda: type(obj).__module__ + "." + type(obj).__qualname__)
    if kind.startswith("circuit"):
        from sdim import Program
        call("text", lambda: str(obj))
        call("operations", lambda: [(op.gate_name, op.qudit_index, op.target_index, op.params) for op in obj.operations])
        call("simulate", lambda: Program(obj).simulate(shots=3))
        call("sample", lambda: Program(obj).sample_measurements(20))
        call("add_gate_after", lambda: (obj.add_gate("X", 0), str(obj))[1])
    elif kind.startswith("program"):
        call("state", lambda: (obj.measurement_results, obj.stabilizer_tableau))
        call("circuits", lambda: [str(c) for c in obj.circuits])
        call("simulate", lambda: obj.simulate())
        call("sample_measurements", lambda: obj.sample_measurements(10))
        call("sample_detectors", lambda: obj.sample_detectors(10))
        call("simulate_frame", lambda: obj.simulate(shots=3))
        call("state_after", lambda: (obj.measurement_results, obj.stabilizer_tableau))
    elif kind == "measurement_results":
        call("value", lambda: obj)
    elif kind.startswith("tableau") or name.startswith("tableau/"):
        def gates():
            t = copy.deepcopy(obj)
            t.hadamard(0)
            if t.num_qudits > 1:
                t.cnot(0, 1)
            return t, t.measure(0) if hasattr(t, "measure") else None
        call("value", lambda: obj)
        call("gates", gates)
    elif kind == "dem" or kind == "generator_lines":
        from diff_corpus import _line_model
        call("text", lambda: str(obj))
        call("lines", lambda: _line_model(obj.to_generator_lines(approximate=True)))
        call("sample", lambda: obj.sample(30, seed=11))
        call("fault_count", lambda: obj.compile_sampler(seed=12).sample_with_fault_count(1, 30, return_fired=True))
    elif kind.startswith("dem_sampler"):
        call("props", lambda: (obj.num_detectors, obj.num_observables, obj.dtype))
        call("sample", lambda: obj.sample(30, return_fired=True))
        call("sample_again", lambda: obj.sample(30))
        call("fault_count", lambda: obj.sample_with_fault_count(1, 30))
    elif kind == "magic_dem":
        call("text", lambda: str(obj))
        call("sample", lambda: obj.compile_sampler(seed=4).sample(30))
    elif kind == "magic_sampler":
        call("props", lambda: (obj.num_detectors, obj.num_observables, obj.dimension, obj.dtype))
        call("sample", lambda: obj.sample(30))
    elif name.startswith("decoder/"):
        call("fingerprint", lambda: obj.fingerprint())
        call("vars", lambda: {k: v for k, v in vars(obj).items()})
        from diff_corpus import build
        from sdim.dem import DetectorErrorModel
        for q in (2, 3):
            def use(q=q):
                dem = DetectorErrorModel.from_circuit(build(rep_spec(q)))
                rng = np.random.default_rng(q)
                dets = (rng.integers(0, q, size=(25, dem.num_detectors)) * (rng.random((25, dem.num_detectors)) < 0.2)).astype(np.int64)
                compiled = obj.compile_decoder_for_dem(dem)
                params = obj.resolved_params(dem) if hasattr(obj, "resolved_params") else None
                if getattr(compiled, "needs_fired", False):
                    return params, "needs fired"
                return params, np.asarray(compiled.decode_shots(dets))
            call(f"compile_decode_q{q}", use)
    elif kind.startswith("compiled_"):
        def decode():
            n = getattr(obj, "num_detectors", None)
            rng = np.random.default_rng(0)
            if n is None:
                return "no num_detectors"
            q = getattr(obj, "dimension", 2)
            dets = rng.integers(0, q, size=(20, n)) * (rng.random((20, n)) < 0.2)
            if getattr(obj, "needs_fired", False):
                return "needs fired"
            return np.asarray(obj.decode_shots(dets.astype(np.int64)))
        call("decode", decode)
    elif kind == "task":
        call("strong_id", lambda: obj.strong_id())
        call("fields", lambda: (obj.json_metadata, obj.dimension, obj.postselection, obj.correction, str(obj.detector_error_model)))
    return out


def make(args):
    from diff_corpus import rng_digest
    built, local = {}, {}
    for name, fn in objects().items():
        try:
            obj = fn()
        except Exception as e:  # noqa: BLE001
            local[name] = {"build": f"{type(e).__name__}: {e}"[:300]}
            continue
        entry = {}
        before = rng_digest()
        blobs = {}
        for protocol in PROTOCOLS:
            try:
                blobs[protocol] = pickle.dumps(obj, protocol=protocol)
            except Exception as e:  # noqa: BLE001
                blobs[protocol] = None
                entry[f"dumps{protocol}"] = f"{type(e).__name__}: {e}"[:300]
        entry["dumps_moves_rng"] = rng_digest() != before
        built[name] = blobs
        # The object itself (after pickling: pickling may settle a lazy result, as documented).
        entry["self"] = probe(name, fn())
        try:
            entry["copy"] = probe(name, copy.copy(fn()))
        except Exception as e:  # noqa: BLE001
            entry["copy"] = f"{type(e).__name__}: {e}"[:300]
        try:
            original = fn()
            entry["deepcopy"] = probe(name, copy.deepcopy(original))
            entry["original_after_deepcopy_used"] = probe(name, original)
        except Exception as e:  # noqa: BLE001
            entry["deepcopy"] = f"{type(e).__name__}: {e}"[:300]
        try:
            original = fn()
            shallow = copy.copy(original)
            probe(name, shallow)
            entry["original_after_copy_used"] = probe(name, original)
        except Exception as e:  # noqa: BLE001
            entry["original_after_copy_used"] = f"{type(e).__name__}: {e}"[:300]
        state = getattr(fn(), "__getstate__", None)
        try:
            st = state() if state else None
            entry["state_keys"] = sorted(st) if isinstance(st, dict) else type(st).__name__
        except Exception as e:  # noqa: BLE001
            entry["state_keys"] = f"{type(e).__name__}: {e}"[:200]
        local[name] = entry
    with open(os.path.join(args.out, f"{args.name}.pkl"), "wb") as f:
        pickle.dump(built, f, protocol=5)
    with open(os.path.join(args.out, f"{args.name}-local.json"), "w") as f:
        json.dump(local, f)


def load(args):
    with open(os.path.join(args.out, f"{args.source}.pkl"), "rb") as f:
        built = pickle.load(f)
    result = {}
    for name, blobs in built.items():
        entry = {}
        for protocol, blob in blobs.items():
            if blob is None:
                entry[str(protocol)] = "not pickled"
                continue
            try:
                obj = pickle.loads(blob)
            except Exception as e:  # noqa: BLE001
                entry[str(protocol)] = {"load": f"{type(e).__module__}.{type(e).__qualname__}: {e}"[:400],
                                        "where": traceback.format_exc().splitlines()[-3][:300]}
                continue
            entry[str(protocol)] = probe(name, obj)
        result[name] = entry
    with open(os.path.join(args.out, f"{args.name}-from-{args.source}.json"), "w") as f:
        json.dump(result, f)


def _env(text):
    name, rest = text.split("=", 1)
    python, _, extra = rest.partition(":")
    return name, python, dict(kv.split("=", 1) for kv in extra.split(",") if kv)


def _spawn(python, extra, argv):
    env = dict(os.environ)
    env.update({"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    for k in ("SDIM_NO_NATIVE", "SDIM_REQUIRE_NATIVE", "SDIM_NATIVE_ISA"):
        env.pop(k, None)
    env.update(extra)
    return subprocess.Popen(["nice", "-n", "19", python, os.path.abspath(__file__), *argv], env=env, cwd="/tmp")


def run(args):
    envs = [_env(e) for e in args.env]
    os.makedirs(args.out, exist_ok=True)
    procs = [_spawn(py, extra, ["make", "--out", args.out, "--name", name]) for name, py, extra in envs]
    for p in procs:
        p.wait()
    jobs = [(py, extra, ["load", "--out", args.out, "--name", name, "--source", src])
            for name, py, extra in envs for src, _, _ in envs]
    running = []
    for job in jobs:
        while len(running) >= 12:
            running.pop(0).wait()
        running.append(_spawn(*job))
    for p in running:
        p.wait()
    report(args.out, [e[0] for e in envs])


def report(out, names):
    lines = []
    local = {n: json.load(open(os.path.join(out, f"{n}-local.json"))) for n in names}
    loaded = {(c, p): json.load(open(os.path.join(out, f"{c}-from-{p}.json"))) for c in names for p in names}
    counts = {}

    def bump(k):
        counts[k] = counts.get(k, 0) + 1

    for c in names:
        lines.append(f"\n## consumer {c}")
        for name in sorted(local[c]):
            entry = local[c][name]
            if "build" in entry:
                lines.append(f"  {name}: not built in {c}: {entry['build']}")
                continue
            if entry.get("dumps_moves_rng"):
                bump("dumps_moves_rng")
                lines.append(f"  FINDING {name}: pickle.dumps moves the global generators in {c}")
            for k in ("copy", "deepcopy", "original_after_deepcopy_used"):
                v = entry.get(k)
                if isinstance(v, dict) and v != entry["self"] and "stream" not in name:
                    bump(f"{k}_differs")
                    diff = [key for key in v if v[key] != entry["self"].get(key)]
                    lines.append(f"  {name}: {k} differs from the object itself in {c}: {diff}")
            for p in names:
                got = loaded[(c, p)].get(name)
                if got is None:
                    if name in loaded[(p, p)]:
                        lines.append(f"  {name}: made by {p} only")
                    continue
                own = loaded[(c, c)].get(name)
                for protocol, res in got.items():
                    if isinstance(res, dict) and "load" in res:
                        bump(f"load_fails_{p}_to_{c}")
                        lines.append(f"  {name} [{p} -> {c}, protocol {protocol}]: LOAD FAILS: {res['load']} ({res['where']})")
                        continue
                    if not isinstance(res, dict):
                        continue
                    ref = own.get(protocol) if own else None
                    if not isinstance(ref, dict):
                        ref = entry["self"]
                    if res == ref:
                        bump("equal")
                        continue
                    diff = [key for key in res if res[key] != ref.get(key)]
                    label = "stream" if "stream" in name else "FINDING"
                    bump(f"{label}_{p}_to_{c}")
                    details = "; ".join(f"{key}: {json.dumps(res[key]['r'])[:160]} vs {json.dumps(ref.get(key, {}).get('r'))[:160]}"
                                        f"{' (rng differs)' if res[key].get('rng') != ref.get(key, {}).get('rng') else ''}"
                                        for key in diff[:3])
                    lines.append(f"  {label} {name} [{p} -> {c}, protocol {protocol}]: differs in {diff}: {details}")
            if loaded[(c, c)].get(name):
                for protocol, res in loaded[(c, c)][name].items():
                    if isinstance(res, dict) and "load" not in res and res != entry["self"] and "stream" not in name:
                        bump("roundtrip_differs_from_self")
                        diff = [key for key in res if res[key] != entry["self"].get(key)]
                        lines.append(f"  {name}: round trip in {c} (protocol {protocol}) differs from the object: {diff}")
    for c in names:
        keys = {n: e.get("state_keys") for n, e in local[c].items() if "program" in n and "state_keys" in e}
        sample = next(iter(keys.items()), None)
        lines.append(f"state keys of a Program in {c}: {sample}")
    text = "counts " + json.dumps(counts, sort_keys=True) + "\n" + "\n".join(lines)
    with open(os.path.join(out, "report.txt"), "w") as f:
        f.write(text + "\n")
    print(text[:8000])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--out", required=True)
    m.add_argument("--name", required=True)
    lo = sub.add_parser("load")
    lo.add_argument("--out", required=True)
    lo.add_argument("--name", required=True)
    lo.add_argument("--source", required=True)
    r = sub.add_parser("run")
    r.add_argument("--env", action="append", required=True)
    r.add_argument("--out", required=True)
    rp = sub.add_parser("report")
    rp.add_argument("out")
    rp.add_argument("names", nargs="+")
    args = ap.parse_args()
    if args.cmd == "make":
        make(args)
    elif args.cmd == "load":
        load(args)
    elif args.cmd == "run":
        run(args)
    else:
        report(args.out, args.names)


if __name__ == "__main__":
    main()
