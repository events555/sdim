"""
The grid as data: circuits, sizes, batch sizes, steps and output forms. No timing code here.

A cell is (circuit, step, batch, output). `batch` is None for a step that runs once per call, and
`output` is None for a step without an output form. Every number in the win table is one cell.
Circuits are described by the arguments of `compare/circuits.py`'s `Spec`.
"""

from __future__ import annotations

# The steps, in the order a tool runs them. Unit is "call" (seconds per call) or "shot".
STEPS = {
    "build": "the circuit object from the operation list",
    "read": "the circuit object from text that keeps REPEAT",
    "loop_dem": "text that keeps REPEAT to a detector error model",
    "dem": "detector error model from the built circuit",
    "frame_setup": "frame sampler made and one shot drawn, on a fresh circuit",
    "frame_sample": "detector samples from the frame sampler",
    "measure_sample": "measurement samples from the frame sampler",
    "dem_setup": "DEM sampler made and one shot drawn, on a fresh model",
    "dem_sample": "detector samples from the DEM sampler",
    "decoder_setup": "decoder made, on a fresh model",
    "decode": "decoding sampled detectors",
    "one_shot": "one noiseless shot on the tableau, on a fresh circuit",
    "one_shot_again": "the same, on a circuit that has run before",
}
SHOT_STEPS = ("frame_sample", "measure_sample", "dem_sample", "decode")
# Steps whose output form matters. "default" is what the tool returns when asked for nothing,
# "packed" is eight detectors (or qubits) per byte.
OUTPUT_STEPS = ("frame_sample", "measure_sample", "dem_sample")
OUTPUTS = ("default", "packed")
# Steps that read text with REPEAT kept, so only circuits marked `loop` have them.
LOOP_STEPS = ("read", "loop_dem")

BATCHES = (1, 64, 1024, 65536, 1048576)
# The batch of the first 2.1 measurements: the largest one a step grew to, which is
# min(2**20, 2**28 // width), for a circuit of `width` measurements or detectors.
GROWN = "grown"

# A circuit: its Spec, the steps it has and the batches of its shot steps. Every step name in
# `skip` is left out.
_ALL = tuple(STEPS)


def _c(spec: dict, *, sets: tuple, steps: tuple = _ALL, batches: tuple = BATCHES) -> dict:
    return {"spec": spec, "sets": sets, "steps": steps, "batches": batches}


def _surface(d_code: int, **kw) -> dict:
    return {"family": "surface", "L": d_code, "rotated": True, "noise": "dep", "p": 0.001, **kw}


def _rep(d_code: int, **kw) -> dict:
    return {"family": "repetition", "L": d_code, "noise": "dep", "p": 0.001, **kw}


# Steps of a circuit that QuickQudits runs: it has no DEM, detectors or decoder.
_RECORDS = ("build", "frame_setup", "frame_sample", "measure_sample", "one_shot", "one_shot_again")

CIRCUITS = {
    "rot-d3": _c(_surface(3), sets=("full",)),
    "rot-d5": _c(_surface(5), sets=("full", "section1")),
    "rot-d11": _c(_surface(11), sets=("full", "section1")),
    "rot-d21": _c(_surface(21), sets=("full", "section1")),
    "rot-d5-r1000": _c(_surface(5, rounds=1000), sets=("full", "section1", "loop")),
    "rot-d3-r5000": _c(_surface(3, rounds=5000), sets=("full", "section1", "loop")),
    "rot-d11-biased": _c(_surface(11, noise="biased"), sets=("full", "section1")),
    "rot-d11-p0.01": _c(_surface(11, p=0.01), sets=("full", "section1")),
    "rep-d9": _c(_rep(9), sets=("full", "section1")),
    "rep-d81": _c(_rep(81), sets=("full", "section1")),
    "rot-d11-q3": _c(_surface(11, d=3), sets=("full", "section1")),
    "rot-d21-q3": _c(_surface(21, d=3), sets=("full", "section1")),
    "rot-d21-q65537": _c(_surface(21, d=65537), sets=("full",), batches=(1, 64, 1024)),
    # Every round with its own ancillas and one-qudit noise, which QuickQudits can run.
    "fresh-rot-d5": _c(_surface(5, noise="dep1", fresh_ancillas=True), sets=("full",), steps=_RECORDS),
    "fresh-rot-d11": _c(_surface(11, noise="dep1", fresh_ancillas=True), sets=("full",), steps=_RECORDS),
    "fresh-rot-d5-q3": _c(_surface(5, d=3, noise="dep1", fresh_ancillas=True), sets=("full",), steps=_RECORDS),
    "fresh-rot-d11-q3": _c(_surface(11, d=3, noise="dep1", fresh_ancillas=True), sets=("full",), steps=_RECORDS),
    # Small circuits for a quick run of every step.
    "quick-rot-d3": _c(_surface(3), sets=("quick",), batches=(1, 64, 1024)),
    "quick-rot-d3-r100": _c(_surface(3, rounds=100), sets=("quick", "loop"), batches=(1, 64)),
    "quick-fresh-rot-d3": _c(_surface(3, noise="dep1", fresh_ancillas=True), sets=("quick",), steps=_RECORDS,
                             batches=(1, 64)),
}

SETS = ("full", "section1", "quick")

# Where 2.0.0 stands (next-version.md, section 1): circuit, step, output, the sdim value and the
# other tools' values. Times are in seconds per call, or per shot for the shot steps, at the
# grown batch. "fresh" and "warm" tableau shots are one_shot and one_shot_again.
_MS, _NS = 1e-3, 1e-9
SECTION1 = [
    ("rot-d21", "build", None, 19.3 * _MS, {"stim": 28.8 * _MS, "xtim": 72.4 * _MS}),
    ("rot-d5-r1000", "build", None, 127 * _MS, {"stim": 96 * _MS, "xtim": 151 * _MS}),
    ("rot-d3-r5000", "build", None, 429 * _MS, {"stim": 229 * _MS, "xtim": 344 * _MS}),
    ("rep-d9", "build", None, 0.41 * _MS, {"stim": 0.25 * _MS, "xtim": 0.39 * _MS}),
    ("rot-d21", "dem", None, 84 * _MS, {"stim": 729 * _MS, "xtim": 325 * _MS}),
    ("rot-d5-r1000", "loop_dem", None, 1822 * _MS, {"stim": 6.3 * _MS}),
    ("rot-d21", "frame_setup", None, 21.7 * _MS, {"stim": 1.1 * _MS, "xtim": 497 * _MS}),
    ("rot-d11", "frame_sample", "default", 480 * _NS, {"stim": 4542 * _NS, "xtim": 472 * _NS}),
    ("rot-d11", "frame_sample", "packed", 333 * _NS, {"stim": 4542 * _NS, "xtim": 472 * _NS}),
    ("rep-d81", "frame_sample", "default", 1609 * _NS, {"stim": 31340 * _NS, "xtim": 1232 * _NS}),
    ("rep-d81", "frame_sample", "packed", 891 * _NS, {"stim": 31340 * _NS, "xtim": 1232 * _NS}),
    ("rot-d21", "dem_setup", None, 28.2 * _MS, {"stim": 25.9 * _MS, "xtim": 66.3 * _MS}),
    ("rep-d81", "dem_setup", None, 7.2 * _MS, {"stim": 2.1 * _MS, "xtim": 4.6 * _MS}),
    ("rot-d11", "dem_sample", "default", 457 * _NS, {"stim": 5007 * _NS, "xtim": 264 * _NS}),
    ("rot-d11", "dem_sample", "packed", 219 * _NS, {"stim": 5007 * _NS, "xtim": 264 * _NS}),
    ("rot-d11-biased", "dem_sample", "default", 1209 * _NS, {"stim": 4755 * _NS, "xtim": 351 * _NS}),
    ("rot-d11-biased", "dem_sample", "packed", 660 * _NS, {"stim": 4755 * _NS, "xtim": 351 * _NS}),
    ("rep-d9", "decoder_setup", None, 0.26 * _MS, {"pymatching": 0.22 * _MS}),
    ("rot-d21", "decode", None, 46050 * _NS, {"pymatching": 53480 * _NS}),
    ("rot-d5-r1000", "decode", None, 183800 * _NS, {"pymatching": 141300 * _NS}),
    ("rot-d3-r5000", "decode", None, 286400 * _NS, {"pymatching": 170000 * _NS}),
    ("rot-d11-biased", "decode", None, 11950 * _NS, {"pymatching": 7783 * _NS}),
    ("rot-d11-p0.01", "decode", None, 157000 * _NS, {"pymatching": 149400 * _NS}),
    ("rot-d21", "one_shot", None, 64.7 * _MS, {"stim": 5.0 * _MS}),
    ("rot-d21", "one_shot_again", None, 10.2 * _MS, {"stim": 5.0 * _MS}),
    ("rot-d11-q3", "measure_sample", "default", 10680 * _NS, {}),
    ("rot-d11-q3", "decode", None, 122500 * _NS, {}),
]


def cells(names, *, steps=None, batches=None, outputs=OUTPUTS):
    """
    The cells of the circuits `names` as (name, step, batch, output), in the order they run:
    steps in `STEPS` order, packed before default (see the README), batches up.
    """
    out = []
    for name in names:
        c = CIRCUITS[name]
        for step in STEPS:
            if step not in c["steps"] or (steps is not None and step not in steps):
                continue
            if step in LOOP_STEPS and "loop" not in c["sets"]:
                continue
            forms = tuple(o for o in ("packed", "default") if o in outputs) if step in OUTPUT_STEPS else (None,)
            sizes = tuple(batches or c["batches"]) if step in SHOT_STEPS else (None,)
            for output in forms:
                for batch in sizes:
                    out.append((name, step, batch, output))
    return out


def circuits_of(set_name: str) -> list[str]:
    return [name for name, c in CIRCUITS.items() if set_name in c["sets"]]
