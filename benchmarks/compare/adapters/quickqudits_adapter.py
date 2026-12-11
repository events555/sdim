"""
The QuickQudits adapter: runs the comparison's steps with QuickQudits at prime d.

Run by run.py with the Python of QuickQudits' environment; see harness.py for the protocol.

QuickQudits (`quickqudits` 1.0.1) simulates Clifford circuits on a stabilizer tableau and samples
noisy circuits with a Pauli frame sampler, `Tableau.sample_measurements_noisy_pf`. It has no reset,
no two-qudit noise, no detectors and no detector error model, and its samplers measure every qudit
once, at the end of the circuit (an M gate is a placeholder that the simulation skips). So it runs
the `fresh_ancillas=True` form of the memory circuits, where every qudit starts in |0>, gets its R
right before its first use and is never touched after its M:

* R is dropped (the qudit is still in |0> there) and the noise after it is kept.
* M stays in the circuit, as QuickQudits' placeholder; the value of record k is the final
  measurement of qudit `record_qudit[k]`.
* H, H_INV, CX, CX_INV are QuickQudits' H, Hdag, CX, CXdag. Both tools use X|k> = |k + 1>,
  Z|k> = w^k |k>, H X H^-1 = Z, H Z H^-1 = X^-1 and CX |c, t> = |c, t + c>; `convention_check`
  tests this on a small circuit at the job's d.
* DEP1(p) is `add_noise_channel(q, p)`, whose scalar form is P[0, 0] = 1 - p and p / (d^2 - 1) for
  each other Weyl operator W_{a,b} = X^a Z^b (up to a phase), which is DEP1 exactly. XERR and PAULI1
  are (d, d) tables P[a, b] (a the X power). DEP2 has no equivalent.
* Detectors and observables are computed from the records with `circuits.detector_values`.

Every noise channel is a dense table of d^2 float64 probabilities, sampled with
`rng.choice(d * d, p=table)` at every noise location of every call, so noisy circuits at large d
do not fit in memory: such cells are reported as "memory" without being attempted.

The circuit is built through the public API, creating each distinct noise model once with
`add_noise_channel` and appending the same NoiseChannel gate for its other locations with
`QuantumCircuit.append` (`options["reuse_noise"] = False` calls `add_noise_channel` every time).
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from circuits import MemoryCircuit, build, detector_values  # noqa: E402
from harness import (NotSupported, Settings, Step, StatsAccumulator, installed_commit, serve, time_call,  # noqa: E402
                     time_per_shot)

NO_DEM = ("QuickQudits 1.0.1 has no detector error model, no detectors and no decoder interface "
          "(it samples measurement outcomes only)")

# The QuickQudits gate name and dagger flag of each IR gate.
GATES = {"M": ("M", False), "H": ("H", False), "H_INV": ("H", True), "CX": ("CNOT", False),
         "CX_INV": ("CNOT", True)}
SKIPPED = ("R", "TICK", "DETECTOR", "OBSERVABLE")
NOISE = ("DEP1", "XERR", "PAULI1")

# Bytes per d^2 entries that one distinct noise model keeps alive in QuickQudits: the normalized
# float64 table in `noise_registry` plus the tuple of d^2 numpy scalars that keys its cache.
MODEL_BYTES = 48
# Bytes per d^2 entries of the temporaries of one noise model in a sampling call and in the build.
CALL_BYTES = 32
# Bytes per qudit and shot of the Pauli frame sampler (x and z frames, the outcome array, its
# record-ordered copy and the detector values), all int64.
SHOT_BYTES = 48


def check_fresh_form(ir: MemoryCircuit) -> None:
    """Raises NotSupported unless each R is the first operation on its qudit and no qudit is used after its M."""
    touched, measured = set(), set()
    for op in ir.ops:
        if op.name in ("TICK", "DETECTOR", "OBSERVABLE"):
            continue
        if op.name == "DEP2":
            raise NotSupported("QuickQudits has no two-qudit noise channel (DEP2)")
        for q in op.targets:
            if q in measured:
                raise NotSupported(f"QuickQudits measures each qudit once, at the end: qudit {q} is used after "
                                   "its measurement (run the fresh_ancillas=True form)")
            if op.name == "R" and q in touched:
                raise NotSupported(f"QuickQudits has no reset: qudit {q} is reset after its first use "
                                   "(run the fresh_ancillas=True form)")
            touched.add(q)
        if op.name == "M":
            measured.update(op.targets)


def noise_model(op, d: int):
    """The `add_noise_channel` argument of a noise op: p for DEP1, else the (d, d) table P[a, b] of X^a Z^b."""
    import numpy as np
    if op.name == "DEP1":
        return float(op.args[0])
    table = np.zeros((d, d), dtype=np.float64)
    if op.name == "XERR":
        table[1:, 0] = op.args[0] / (d - 1)
    elif op.name == "PAULI1":
        px, py, pz = op.args
        table[1:, 0] = px / (d - 1)
        table[1:, 1:] = py / (d - 1) ** 2
        table[0, 1:] = pz / (d - 1)
    else:
        raise ValueError(f"not a one-qudit noise op: {op.name}")
    table[0, 0] = 1.0 - table.sum()
    return table


def noise_table(op, d: int):
    """The full (d, d) table of a noise op, as QuickQudits stores it (DEP1 included)."""
    import numpy as np
    model = noise_model(op, d)
    if isinstance(model, float):
        table = np.full((d, d), model / (d * d - 1))
        table[0, 0] = 1.0 - model
        return table
    return model


def noise_keys(ir: MemoryCircuit) -> list:
    return list(dict.fromkeys((op.name, op.args) for op in ir.ops if op.name in NOISE))


def check_memory(ir: MemoryCircuit, settings: Settings, shots: int = 0) -> None:
    """Raises MemoryError, without trying, when the dense noise tables would not fit in the memory limit."""
    models = len(noise_keys(ir))
    if not models:
        return
    d2 = ir.d * ir.d
    need = (models * MODEL_BYTES + CALL_BYTES) * d2 + SHOT_BYTES * ir.num_qudits * shots
    limit = 0.75 * settings.memory_mb * 1e6
    if need > limit:
        raise MemoryError(f"not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = {d2:.3g} "
                          f"Weyl probabilities; {models} noise models need about {need / 1e9:.3g} GB, over 75% of "
                          f"the {settings.memory_mb} MB limit")


def to_qq(ir: MemoryCircuit, reuse_noise: bool = True):
    """The fresh-form IR circuit as a `quickqudits.QuantumCircuit` (see the module docstring)."""
    import quickqudits as qq
    check_fresh_form(ir)
    d = ir.d
    qc = qq.QuantumCircuit(ir.num_qudits, d)
    gates = {}      # one NoiseChannel gate per distinct noise op
    models = {}     # and its add_noise_channel argument
    for op in ir.ops:
        name = op.name
        t = op.targets
        if name in SKIPPED:
            continue
        if name == "M":
            for q in t:
                qc.M(q)
        elif name == "H":
            for q in t:
                qc.H(q)
        elif name == "H_INV":
            for q in t:
                qc.Hdag(q)
        elif name == "CX":
            for c, q in zip(t[0::2], t[1::2]):
                qc.CX(c, q)
        elif name == "CX_INV":
            for c, q in zip(t[0::2], t[1::2]):
                qc.CXdag(c, q)
        elif name in NOISE:
            key = (name, op.args)
            for q in t:
                if reuse_noise and key in gates:
                    qc.append(gates[key], (q,))
                    continue
                if key not in models:
                    models[key] = noise_model(op, d)
                qc.add_noise_channel(q, models[key])
                gates[key] = qc.ops[-1][0]
        else:
            raise NotSupported(f"QuickQudits has no equivalent of {name}")
    return qc


def check_translation(ir: MemoryCircuit, qc) -> dict:
    """
    Checks the QuickQudits circuit op by op against the IR: gate name, qudits and dagger flag of
    every gate, and the stored Weyl table of every noise channel. Raises AssertionError.
    """
    import numpy as np
    expected = []
    for op in ir.ops:
        t = list(op.targets)
        if op.name in SKIPPED:
            continue
        if op.name in ("CX", "CX_INV"):
            expected += [(GATES[op.name], (c, q), None) for c, q in zip(t[0::2], t[1::2])]
        elif op.name in GATES:
            expected += [(GATES[op.name], (q,), None) for q in t]
        elif op.name in NOISE:
            expected += [(("NOISE_CHANNEL", False), (q,), op) for q in t]
        else:
            raise AssertionError(f"unexpected op {op.name}")
    ops = qc.ops
    assert len(ops) == len(expected), f"{len(ops)} QuickQudits ops for {len(expected)} expected"
    seen = {}
    for k, ((gate, qudits, dagger), ((name, dag), want, noise_op)) in enumerate(zip(ops, expected)):
        assert (str(gate.name).upper(), tuple(qudits), bool(dagger)) == (name, want, dag), \
            f"op {k}: {gate.name} {qudits} dagger={dagger}, expected {name} {want} dagger={dag}"
        if noise_op is not None:
            key = (noise_op.name, noise_op.args)
            if gate.model_id in seen:
                assert seen[gate.model_id] == key, f"op {k}: noise model {gate.model_id} holds two channels"
                continue
            seen[gate.model_id] = key
            stored = np.asarray(qc.noise_registry[gate.model_id]).reshape(ir.d, ir.d)
            np.testing.assert_allclose(stored, noise_table(noise_op, ir.d), rtol=1e-12, atol=1e-15,
                                       err_msg=f"op {k}: noise table of {noise_op.name}{noise_op.args}")
    assert len(set(seen.values())) == len(noise_keys(ir))
    return {"ops": len(ops), "noise_models": len(seen)}


def convention_check(d: int, engine: str = "python") -> list[int]:
    """
    Outcomes of X(0); H, Z, H^-1 in that order on qudit 1, the operator H^-1 Z H = X; CXdag(0, 2);
    CX(0, 3) on |0000>, which are [1, 1, d - 1, 1] under the IR's conventions (H X H^-1 = Z,
    H Z H^-1 = X^-1, CX |c, t> = |c, t + c>), on one of
    QuickQudits' two tableau engines: "python" (the per-gate rules its Pauli frame sampler uses) or
    "numba" (its `apply_circuit` default, used by `tableau_run`).
    """
    import quickqudits as qq
    qc = qq.QuantumCircuit(4, d)
    qc.X(0)
    qc.H(1)
    qc.Z(1)
    qc.Hdag(1)
    qc.CXdag(0, 2)
    qc.CX(0, 3)
    tab = qq.Tableau(4, d)
    tab.apply_circuit(qc, engine=engine)
    return [int(v) for v in tab.measure_all(seed=1)[1]]


def versions() -> dict:
    import importlib.metadata as md
    import quickqudits  # noqa: F401  (imported here, as the sdim adapter imports sdim, not in a timed call)
    out = {}
    for name in ("quickqudits", "numpy", "numba", "llvmlite", "matplotlib"):
        try:
            out[name] = md.version(name)
        except Exception:
            pass
    commit = installed_commit("quickqudits")
    if commit:
        out["quickqudits_commit"] = commit
    return out


def _qc(ctx):
    """The circuit, built and checked op by op once (so a sampling step can run without the build step)."""
    def make():
        check_memory(ctx.ir, ctx.settings)
        qc = to_qq(ctx.ir, ctx.settings.options.get("reuse_noise", True))
        check_translation(ctx.ir, qc)
        return qc
    return ctx.get("qc", make)


def _clean(ctx):
    """The noiseless circuit of the spec, as IR and QuickQudits circuit."""
    def make():
        ir = build(ctx.spec.replace(noise="none"))
        return ir, to_qq(ir)
    return ctx.get("clean", make)


def _shot_cap(ctx) -> int:
    """Shots per sampling call that fit in about 40% of the memory limit."""
    return int(max(256, 0.4 * ctx.settings.memory_mb * 1e6 / (SHOT_BYTES * ctx.ir.num_qudits)))


def _capped(ctx) -> Settings:
    cap = _shot_cap(ctx)
    s = Settings.from_dict({**ctx.settings.to_dict(), "max_shots": min(ctx.settings.max_shots, cap)})
    s.min_batch = min(s.min_batch, s.max_shots)
    return s


def _sampler(ctx, offset: int):
    """sample(n) -> (n, num_qudits) outcomes of the Pauli frame sampler, one RNG stream across calls."""
    import numpy as np
    import quickqudits as qq
    qc = _qc(ctx)
    n, d = ctx.ir.num_qudits, ctx.ir.d
    rng = np.random.default_rng(ctx.settings.seed + offset)
    return lambda shots: qq.Tableau(n, d).sample_measurements_noisy_pf(qc, shots, rng=rng)


def _records(ctx, out):
    return out[:, ctx.ir.record_qudit]


def step_build(ctx):
    check_memory(ctx.ir, ctx.settings)
    reuse = ctx.settings.options.get("reuse_noise", True)
    out = time_call(lambda: to_qq(ctx.ir, reuse), ctx.settings)
    extra = check_translation(ctx.ir, to_qq(ctx.ir, reuse))
    # The Python engine here, so that the build step does not load the Numba kernels of `tableau_run`
    # before that step's first call; `tableau_run` checks the Numba engine after its timing.
    got = convention_check(ctx.ir.d, "python")
    want = [1, 1, ctx.ir.d - 1, 1]
    assert got == want, f"gate conventions differ: {got}, expected {want}"
    out["extra"] = {**extra, "translation": "checked op by op", "conventions": "ok", "reuse_noise": reuse}
    return out


def step_tableau_run(ctx):
    """One noiseless shot on the tableau: Tableau(n, d), apply_circuit (Numba), measure_all."""
    import numpy as np
    import quickqudits as qq
    ir, qc = _clean(ctx)
    n, d = ir.num_qudits, ir.d
    rng = np.random.default_rng(ctx.settings.seed + 5)

    def run():
        tab = qq.Tableau(n, d)
        tab.apply_circuit(qc)
        return tab.measure_all(rng=rng, in_place=True)[1]

    out = time_call(run, ctx.settings)
    t0 = time.perf_counter()
    tab = qq.Tableau(n, d)
    tab.apply_circuit(qc)
    t1 = time.perf_counter()
    m = tab.measure_all(rng=rng, in_place=True)[1]
    t2 = time.perf_counter()
    dets, obs = detector_values(ir, np.asarray(m, dtype=np.int64)[None, ir.record_qudit])
    got = convention_check(d, "numba")
    assert got == [1, 1, d - 1, 1], f"gate conventions of the Numba engine differ: {got}"
    out["extra"] = {"conventions_numba": "ok", "apply_circuit_s": t1 - t0, "measure_all_s": t2 - t1, "qudits": n,
                    "tableau_dtype": str(tab.X.dtype), "nonzero_detectors": int(np.count_nonzero(dets)),
                    "nonzero_observables": int(np.count_nonzero(obs)), "detectors": int(dets.shape[1])}
    return out


def step_frame_compile(ctx):
    sample = _sampler(ctx, 0)
    return time_call(lambda: detector_values(ctx.ir, _records(ctx, sample(1))), ctx.settings)


def step_frame_sample(ctx):
    check_memory(ctx.ir, ctx.settings, _shot_cap(ctx))
    sample = _sampler(ctx, 0)
    out = time_per_shot(lambda n: detector_values(ctx.ir, _records(ctx, sample(n))), _capped(ctx))
    out["extra"] = {"max_shots_per_call": _capped(ctx).max_shots}
    return out


def step_measure_sample(ctx):
    check_memory(ctx.ir, ctx.settings, _shot_cap(ctx))
    sample = _sampler(ctx, 1)
    out = time_per_shot(sample, _capped(ctx))
    out["extra"] = {"max_shots_per_call": _capped(ctx).max_shots}
    return out


def _stats(ctx, sample, columns: int, convert) -> dict:
    import numpy as np
    pairs = columns <= ctx.settings.options.get("max_pair_columns", 512)
    chunk = min(ctx.settings.chunk, _shot_cap(ctx))
    acc = None
    done = 0
    while done < ctx.settings.shots:
        n = min(chunk, ctx.settings.shots - done)
        a, b = convert(_records(ctx, sample(n)))
        if acc is None:
            acc = StatsAccumulator(a.shape[1], b.shape[1], ctx.ir.d, pairs=pairs)
        acc.add(a, b)
        done += n
    return {"unit": "shots", "values": [], "shots": done, "extra": {"stats": acc.to_dict()}}


def step_stats_frame(ctx):
    check_memory(ctx.ir, ctx.settings, _shot_cap(ctx))
    return _stats(ctx, _sampler(ctx, 2), ctx.ir.num_detectors + ctx.ir.num_observables,
                  lambda rec: detector_values(ctx.ir, rec))


def step_stats_measure(ctx):
    import numpy as np
    check_memory(ctx.ir, ctx.settings, _shot_cap(ctx))
    return _stats(ctx, _sampler(ctx, 4), ctx.ir.num_records,
                  lambda rec: (rec, np.zeros((rec.shape[0], 0), dtype=np.int64)))


def step_no_dem(ctx):
    raise NotSupported(NO_DEM)


STEPS = {
    "build": Step(step_build),
    "tableau_run": Step(step_tableau_run),
    "frame_compile": Step(step_frame_compile),
    "frame_sample": Step(step_frame_sample),
    "measure_sample": Step(step_measure_sample),
    "stats_frame": Step(step_stats_frame),
    "stats_measure": Step(step_stats_measure),
}
for _name in ("dem", "dem_compile", "dem_sample", "decoder_compile", "decode", "ler", "stats_dem", "dem_lines"):
    STEPS[_name] = Step(step_no_dem)


if __name__ == "__main__":
    serve("quickqudits", versions, STEPS)
