"""
Decoder set-up of one comparison cell, measured in this (fresh) process. Prints one JSON line.

    python benchmarks/bench_decoder_setup.py <sdim|stim> <repetition|rotated|unrotated> <L> [reps=7]

The harness's decoder_compile row (benchmarks/compare) builds the decoder again and again on one
cached model, so it times a warm build. This script also times builds on fresh models, the first
build in the process and the first decodes. Building the model is never timed, as in
decoder_compile, and the cells are the harness's circuits (`circuits.build`, d = 2, "dep" noise,
p = 0.001):

    sdim   shepherd's default "pymatching" decoder on DetectorErrorModel.from_circuit
    stim   pymatching.Matching.from_detector_error_model on stim's decompose_errors=True model
           (stim's decomposition is not timed; sdim's build includes its own)

It reports:

    import   importing the tool's decoder (sdim: sdim.dem, shepherd.decoder and the pymatching
             decoder module, whose import warms its kernels; stim: stim and pymatching)
    first    the first decoder build in the process (dem0; the model and the shots are made before)
    decode1  the first decode of the harness's min_shots = 16 shots on that decoder (sdim:
             decode_shots on uint8 rows; stim: decode_batch on bit-packed rows); decode2 is the
             same call again
    fresh    `reps` builds, each on a model just built (untimed) from a fresh circuit object
    warm     `reps` builds on dem0 again (what decoder_compile times), interleaved with `fresh`,
             after one untimed warm-up

Run each (tool, cell) in its own process, pinned to one idle core with one thread, and take the
median over several processes, alternating the tools' order. Diagnostics (environment variables,
off by default; they change what is timed only as stated):

    DECSETUP_GC=collect  an untimed gc.collect() before each fresh and warm build
    DECSETUP_GC=trace    a gc.callbacks hook sums the collector's time inside each build
                         ("fresh_gc"/"warm_gc": [seconds, highest generation, collections])
    DECSETUP_DEMGC=1     with trace, sdim only: the harness's `dem` step (from_circuit, the model
                         dropped inside the timer) against keeping the model and making the next
                         Python call, with the collections inside each
    DECSETUP_FAST=1      sdim's opt-in fast=True decoder (may break ties differently)

sdim's model build pauses the collector (sdim.dem._gc_paused) and the pending gen-0 count of its
objects survives the pause, so the next Python code that allocates runs one gen-0 collection of the
model: a fresh build pays it, a warm build and the harness's `dem` row do not.
"""
import json
import os
import statistics
import sys
import time

pc = time.perf_counter
if len(sys.argv) < 4:
    raise SystemExit(__doc__)
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tool, cell, L = sys.argv[1], sys.argv[2], int(sys.argv[3])
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 7
sys.path[:0] = [os.path.join(repo, "benchmarks", "compare"), os.path.join(repo, "benchmarks", "compare", "adapters")]
from circuits import Spec, build, to_stim_text  # noqa: E402

family = "repetition" if cell == "repetition" else "surface"
ir = build(Spec(family=family, L=L, d=2, rotated=(cell != "unrotated"), noise="dep", p=0.001))
SEED, MIN_SHOTS = 12345, 16
out = {"tool": tool, "cell": f"{cell} L={L}", "pid": os.getpid()}

if tool == "sdim":
    t = pc()
    from sdim.dem import DetectorErrorModel
    from shepherd.decoder import Decoder
    import shepherd.decoders.pymatching_binarized_qudit_syndromes  # noqa: F401
    out["import"] = pc() - t
    from sdim_adapter import to_sdim

    def make():
        return DetectorErrorModel.from_circuit(to_sdim(ir))

    # diagnostic only: DECSETUP_FAST=1 times the opt-in fast=True setting (may break ties differently)
    PARAMS = {"fast": True} if os.environ.get("DECSETUP_FAST") == "1" else {}

    def compile_(dem):
        return Decoder.create("pymatching", **PARAMS).compile_decoder_for_dem(dem)

    def shots(dem):
        return dem.compile_sampler(SEED, dtype="auto").sample(MIN_SHOTS)[0]

    def decode(dec, dets):
        return dec.decode_shots(dets)
else:
    t = pc()
    import stim
    import pymatching
    out["import"] = pc() - t
    text = to_stim_text(ir)

    def make():
        return stim.Circuit(text).detector_error_model(decompose_errors=True)

    def compile_(dem):
        return pymatching.Matching.from_detector_error_model(dem)

    def shots(dem):
        return stim.Circuit(text).detector_error_model().compile_sampler(seed=SEED).sample(
            MIN_SHOTS, bit_packed=True)[0]

    def decode(dec, dets):
        return dec.decode_batch(dets, bit_packed_shots=True, bit_packed_predictions=True)

t = pc()
dem0 = make()
out["model"] = pc() - t
dets = shots(dem0)
t = pc()
dec0 = compile_(dem0)
out["first"] = pc() - t
t = pc()
decode(dec0, dets)
out["decode1"] = pc() - t
t = pc()
decode(dec0, dets)
out["decode2"] = pc() - t
del dec0
compile_(dem0)
fresh, warm = [], []
GC = os.environ.get("DECSETUP_GC", "")    # diagnostic only: "collect" = gc.collect() untimed before each build,
import gc  # noqa: E402                    # "trace" = sum the collector's time inside each timed build
BUCKET = None


def _gc_hook(phase, info):
    global _gc_t
    if BUCKET is None:
        return
    if phase == "start":
        _gc_t = pc()
    else:
        BUCKET[0] += pc() - _gc_t
        BUCKET[1] = max(BUCKET[1], info["generation"])
        BUCKET[2] += 1


if GC == "trace":
    gc.callbacks.append(_gc_hook)
fresh_gc, warm_gc = [], []
for _ in range(reps):
    dem = make()
    if GC == "collect":
        gc.collect()
    BUCKET = [0.0, -1, 0]
    t = pc()
    compile_(dem)
    fresh.append(pc() - t)
    fresh_gc.append(BUCKET)
    BUCKET = None
    del dem
    if GC == "collect":
        gc.collect()
    BUCKET = [0.0, -1, 0]
    t = pc()
    compile_(dem0)
    warm.append(pc() - t)
    warm_gc.append(BUCKET)
    BUCKET = None
out["fresh"], out["warm"] = fresh, warm
out["gc"] = GC
if GC == "trace":
    out["fresh_gc"], out["warm_gc"] = fresh_gc, warm_gc  # [seconds, highest generation, collections] per build
out["fast"] = bool(globals().get("PARAMS"))
if GC == "trace" and tool == "sdim" and os.environ.get("DECSETUP_DEMGC") == "1":
    # diagnostic only: the harness's `dem` step (DetectorErrorModel.from_circuit on its cached
    # circuit, result dropped inside the timer) against keeping the model and making the next
    # Python call, where CPython 3.12 runs a collection that the allocations scheduled
    def noop():
        pass

    c = to_sdim(ir)
    DetectorErrorModel.from_circuit(c)
    noop()
    h, hgc, between, k, kgc = [], [], [], [], []
    for _ in range(reps):
        BUCKET = [0.0, -1, 0]
        t = pc()
        DetectorErrorModel.from_circuit(c)
        h.append(pc() - t)
        hgc.append(BUCKET)
        BUCKET = [0.0, -1, 0]
        noop()
        between.append(BUCKET)
        BUCKET = [0.0, -1, 0]
        t = pc()
        kept = DetectorErrorModel.from_circuit(c)
        noop()
        k.append(pc() - t)
        kgc.append(BUCKET)
        BUCKET = None
        counts = gc.get_count()
        del kept
    out["dem_harness"], out["dem_harness_gc"], out["dem_between_gc"] = h, hgc, between
    out["dem_kept"], out["dem_kept_gc"], out["gc_count_after_kept"] = k, kgc, counts
    out["mechanisms"] = len(dem0.mechanisms)
out["fresh_med"], out["warm_med"] = statistics.median(fresh), statistics.median(warm)
print(json.dumps(out), flush=True)
