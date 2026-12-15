"""
Independent round-5 re-measurement driver (not the bench session's adapters or run.py).

One fresh process per (tool, cell, step): `python r5_driver.py TOOL STEP FAMILY L [--d D] [--noise dep]
[--fresh] [--packed] [--reps 9]` prints one JSON line.  Only `circuits.build/to_stim_text` (the cell
definition) and `sdim_adapter.to_sdim` (the IR to sdim translation) are reused; every timed call is
written here from each tool's documentation.

Setup steps (kind "call"): the input object is built OUTSIDE the timer for every repetition
(`--same` reuses one object to show the cached cost). Sampling steps (kind "shot"): one batch size
chosen so that a call takes about 0.3 s, then the median of `reps` batches, in seconds per shot.
Threads: every *_NUM_THREADS variable is 1.
"""
import argparse
import gc
import json
import os
import statistics
import sys
import time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
          "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[v] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "..", "adapters"))

from circuits import Spec, build, to_stim_text  # noqa: E402


def timed_calls(fn, prepare, reps, warm=2):
    def once():
        a = prepare()
        gc.collect()
        t = time.perf_counter()
        fn(a)
        return time.perf_counter() - t
    first = once()
    for _ in range(warm):
        once()
    vals = [once() for _ in range(reps)]
    return {"unit": "s", "first": first, "median": statistics.median(vals), "min": min(vals), "max": max(vals),
            "n": reps}


def timed_batches(sample, reps, target=0.3, min_n=4096, max_n=1 << 20, warm=1):
    t = time.perf_counter()
    sample(16)
    first = time.perf_counter() - t
    n = min_n
    while True:
        t = time.perf_counter()
        sample(n)
        el = time.perf_counter() - t
        if el >= target or n >= max_n:
            break
        n = min(max_n, max(2 * n, int(n * min(target / max(el, 1e-6), 16))))
    for _ in range(warm):
        sample(n)
    vals = []
    for _ in range(reps):
        gc.collect()
        t = time.perf_counter()
        sample(n)
        vals.append((time.perf_counter() - t) / n)
    return {"unit": "s/shot", "first16": first, "median": statistics.median(vals), "min": min(vals),
            "max": max(vals), "batch": n, "n": reps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tool")
    ap.add_argument("step")
    ap.add_argument("family")
    ap.add_argument("L", type=int)
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--noise", default="dep")
    ap.add_argument("--p", type=float, default=0.001)
    ap.add_argument("--fresh-anc", action="store_true")
    ap.add_argument("--packed", action="store_true")
    ap.add_argument("--same", action="store_true", help="reuse one input object (cached cost)")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--vary", action="store_true", help="each repetition uses a different noise strength, so no cache keyed by circuit content can hit")
    ap.add_argument("--reps", type=int, default=9)
    a = ap.parse_args()

    rotated = a.family != "unrotated"
    fam = "repetition" if a.family == "repetition" else "surface"
    spec = Spec(fam, a.L, d=a.d, rotated=rotated, noise=a.noise, p=a.p, fresh_ancillas=a.fresh_anc)
    t0 = time.perf_counter()
    ir = build(spec)
    cell = {"tool": a.tool, "step": a.step, "key": spec.key(), "packed": a.packed, "same": a.same,
            "fast": a.fast, "vary": a.vary}
    fn = globals()[f"run_{a.tool}"]
    cell["result"] = fn(a, spec, ir)
    cell["build_ir_s"] = time.perf_counter() - t0
    print(json.dumps(cell))


COUNTER = [0]


def varied_ir(a, spec):
    """A circuit of the same shape whose noise strength differs by about 1e-6 relative at every call."""
    COUNTER[0] += 1
    return build(spec.replace(p=spec.p * (1 + 1e-6 * COUNTER[0])))


def prep_for(a, make):
    if a.same:
        obj = make()
        return lambda: obj
    return make


def run_sdim(a, spec, ir):
    import numpy as np
    from sdim import Program
    from sdim.dem import DetectorErrorModel
    from sdim_adapter import to_sdim
    np.random.seed(1)
    import random
    random.seed(1)
    step = a.step
    cur = (lambda: varied_ir(a, spec)) if a.vary else (lambda: ir)
    if step == "frame_setup":
        return timed_calls(lambda c: Program(c).sample_detectors(1, dtype="auto"), prep_for(a, lambda: to_sdim(cur())), a.reps)
    if step == "dem":
        return timed_calls(DetectorErrorModel.from_circuit, prep_for(a, lambda: to_sdim(cur())), a.reps)
    if step == "dem_setup":
        return timed_calls(lambda m: m.compile_sampler(1, dtype="auto", fast=a.fast).sample(1),
                           prep_for(a, lambda: DetectorErrorModel.from_circuit(to_sdim(cur()))), a.reps)
    if step == "decoder_setup":
        from shepherd.decoder import Decoder
        return timed_calls(lambda m: Decoder.create("pymatching").compile_decoder_for_dem(m),
                           prep_for(a, lambda: DetectorErrorModel.from_circuit(to_sdim(cur()))), a.reps)
    if step == "frame_sample":
        prog = Program(to_sdim(ir))
        return timed_batches(lambda n: prog.sample_detectors(n, dtype="auto", bit_packed=a.packed), a.reps)
    if step == "dem_sample":
        s = DetectorErrorModel.from_circuit(to_sdim(ir)).compile_sampler(1, dtype="auto", fast=a.fast)
        return timed_batches(lambda n: s.sample(n, bit_packed=a.packed), a.reps)
    if step == "measure_sample":
        prog = Program(to_sdim(ir))
        return timed_batches(lambda n: prog.sample_measurements(n, dtype="auto"), a.reps)
    if step == "decode":
        from shepherd.decoder import Decoder
        dem = DetectorErrorModel.from_circuit(to_sdim(ir))
        dec = Decoder.create("pymatching").compile_decoder_for_dem(dem)
        n = int(max(1024, min(1 << 20, 2e8 // ir.num_detectors)))
        dets, _ = dem.compile_sampler(2, dtype="auto").sample(n)
        return timed_batches(lambda k: dec.decode_shots(dets[:k]), a.reps, max_n=n)
    if step in ("tableau_sim", "tableau_array"):
        from sdim_adapter import _without_fresh_resets
        clean = build(spec.replace(noise="none"))
        clean = _without_fresh_resets(clean)

        def run(c):
            if step == "tableau_sim":
                Program(c).simulate(shots=1)
            else:
                Program(c).sample_measurements(1, method="tableau")
        return timed_calls(run, prep_for(a, lambda: to_sdim(clean)), a.reps)
    raise SystemExit(f"unknown sdim step {step}")


def run_stim(a, spec, ir):
    import stim
    text = to_stim_text(ir)
    step = a.step
    mk = (lambda: stim.Circuit(to_stim_text(varied_ir(a, spec)))) if a.vary else (lambda: stim.Circuit(text))
    if step == "frame_setup":
        return timed_calls(lambda c: c.compile_detector_sampler(seed=1).sample(1, separate_observables=True,
                                                                              bit_packed=True), prep_for(a, mk), a.reps)
    if step == "dem":
        return timed_calls(lambda c: c.detector_error_model(), prep_for(a, mk), a.reps)
    if step == "dem_setup":
        dem = mk().detector_error_model()
        return timed_calls(lambda m: m.compile_sampler(seed=1).sample(1, bit_packed=True), lambda: dem, a.reps)
    if step == "decoder_setup":
        import pymatching
        dem = mk().detector_error_model(decompose_errors=True)
        return timed_calls(lambda m: pymatching.Matching.from_detector_error_model(m), lambda: dem, a.reps)
    if step == "frame_sample":
        s = mk().compile_detector_sampler(seed=1)
        return timed_batches(lambda n: s.sample(n, separate_observables=True, bit_packed=a.packed), a.reps)
    if step == "dem_sample":
        s = mk().detector_error_model().compile_sampler(seed=1)
        return timed_batches(lambda n: s.sample(n, bit_packed=a.packed), a.reps)
    if step == "measure_sample":
        s = mk().compile_sampler(seed=1)
        return timed_batches(lambda n: s.sample(n, bit_packed=a.packed), a.reps)
    if step == "decode":
        import pymatching
        c = mk()
        dem = c.detector_error_model(decompose_errors=True)
        m = pymatching.Matching.from_detector_error_model(dem)
        n = int(max(1024, min(1 << 20, 2e8 // ir.num_detectors)))
        dets, _, _ = c.detector_error_model().compile_sampler(seed=2).sample(n, bit_packed=True)
        return timed_batches(lambda k: m.decode_batch(dets[:k], bit_packed_shots=True, bit_packed_predictions=True),
                             a.reps, max_n=n)
    if step == "tableau":
        from sdim_adapter import _without_fresh_resets
        clean = _without_fresh_resets(build(spec.replace(noise="none")))
        c = stim.Circuit(to_stim_text(clean))

        def run(c):
            sim = stim.TableauSimulator(seed=1)
            sim.do_circuit(c)
            return sim.current_measurement_record()
        return timed_calls(run, lambda: c, a.reps)
    raise SystemExit(f"unknown stim step {step}")


def run_xtim(a, spec, ir):
    import xtim
    text = to_stim_text(ir)
    step = a.step
    if step == "frame_setup":
        return timed_calls(lambda t: xtim.compile_twirl_sampler(t, selfcheck=0).sample(1, seed=1),
                           (lambda: to_stim_text(varied_ir(a, spec))) if a.vary else (lambda: text), a.reps)
    if step == "frame_sample":
        s = xtim.compile_twirl_sampler(text, selfcheck=0)
        return timed_batches(lambda n: s.sample(n, seed=1, threads=1), a.reps)
    if step in ("dem", "dem_setup", "dem_sample"):
        c = xtim.Circuit(text)
        dem_text = c.detector_error_model_text()
        if step == "dem":
            return timed_calls(lambda cc: cc.detector_error_model_text(), lambda: xtim.Circuit(text), a.reps)
        if step == "dem_setup":
            return timed_calls(lambda t: xtim.XdemSampler(t).sample(1, seed=1, status=False, compute_cspace=False),
                               lambda: dem_text, a.reps)
        s = xtim.XdemSampler(dem_text)
        return timed_batches(lambda n: s.sample(n, seed=1, threads=1, status=False, compute_cspace=False), a.reps)
    raise SystemExit(f"unknown xtim step {step}")


def run_qq(a, spec, ir):
    import numpy as np
    import quickqudits as qq
    from quickqudits_adapter import to_qq
    step = a.step
    n, d = ir.num_qudits, ir.d
    rng = np.random.default_rng(1)
    qc = to_qq(ir)
    if step == "frame_setup":
        return timed_calls(lambda c: qq.Tableau(n, d).sample_measurements_noisy_pf(c, 1, rng=rng),
                           prep_for(a, lambda: to_qq(ir)), a.reps)
    if step == "measure_sample":
        return timed_batches(lambda k: qq.Tableau(n, d).sample_measurements_noisy_pf(qc, k, rng=rng), a.reps,
                             max_n=1 << 16)
    if step == "tableau":
        clean = build(spec.replace(noise="none"))
        cq = to_qq(clean)

        def run(c):
            tab = qq.Tableau(n, d)
            tab.apply_circuit(c)
            return tab.measure_all(rng=rng, in_place=True)[1]
        return timed_calls(run, lambda: cq, a.reps)
    raise SystemExit(f"unknown qq step {step}")


if __name__ == "__main__":
    main()
