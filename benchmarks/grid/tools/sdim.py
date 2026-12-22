"""sdim, from the checkout `args.repo`, with its own decoder (shepherd) for the decoding steps."""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

from api import Case, NotSupported

NAME = "sdim"
PYTHON_ENV = ("GRID_PYTHON_SDIM",)
REFERENCE = True


def _import(args):
    """sdim of the checkout `args.repo`, ahead of any installed one."""
    repo = Path(args.repo).resolve()
    sys.path[:0] = [str(repo), str(repo / "shepherd" / "src")]
    import sdim
    if not Path(sdim.__file__).resolve().is_relative_to(repo):
        raise RuntimeError(f"sdim came from {sdim.__file__}, not from {repo}")
    return sdim


def versions(args) -> dict:
    sdim = _import(args)
    import numpy
    import sdim._backend as backend
    if backend.backend() != "native" and not os.environ.get("SDIM_NO_NATIVE"):
        raise RuntimeError("the compiled part of sdim is not built in " + args.repo
                           + " (set SDIM_NO_NATIVE=1 to time without it)")
    import subprocess
    git = ["git", "-C", args.repo]
    commit = subprocess.run(git + ["rev-parse", "--short=12", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(git + ["status", "--porcelain", "--", "sdim", "native", "shepherd/src"],
                           capture_output=True, text=True).stdout.strip()
    return {"sdim": getattr(sdim, "__version__", None), "commit": commit, "dirty": bool(dirty),
            "backend": backend.report(), "file": sdim.__file__, "numpy": numpy.__version__}


class Runner:
    def __init__(self, ir, spec, args):
        _import(args)
        import numpy as np
        from adapters.sdim_adapter import _without_fresh_resets, to_sdim
        self.ir, self.spec, self.args = ir, spec, args
        self.to_sdim, self.without_resets = to_sdim, _without_fresh_resets
        random.seed(args.seed)
        np.random.seed(args.seed)
        self._cache = {}

    def _get(self, name, make):
        if name not in self._cache:
            self._cache[name] = make()
        return self._cache[name]

    def _circuit(self):
        return self._get("circuit", lambda: self.to_sdim(self.ir))

    def _program(self):
        from sdim import Program
        return self._get("program", lambda: Program(self._circuit()))

    def _dem(self):
        from sdim.dem import DetectorErrorModel
        return self._get("dem", lambda: DetectorErrorModel.from_circuit(self._circuit()))

    def _fresh_dem(self):
        from sdim.dem import DetectorErrorModel
        return DetectorErrorModel.from_circuit(self.to_sdim(self.ir))

    def _text(self):
        from loops import loop_text
        if self.ir.d != 2:
            raise NotSupported("the grid writes REPEAT text for q = 2 only")
        return self._get("text", lambda: loop_text(self.spec))

    def _packed(self, output) -> bool:
        if output == "packed" and self.ir.d != 2:
            raise NotSupported("bit-packed rows are for q = 2")
        return output == "packed"

    def build(self, batch, output):
        return Case(lambda: self.to_sdim(self.ir))

    def read(self, batch, output):
        from sdim.stim_io import from_stim
        text = self._text()
        return Case(lambda: from_stim(text))

    def loop_dem(self, batch, output):
        from sdim.dem import DetectorErrorModel
        from sdim.stim_io import from_stim
        text = self._text()
        return Case(lambda: DetectorErrorModel.from_circuit(from_stim(text)))

    def dem(self, batch, output):
        from sdim.dem import DetectorErrorModel
        return Case(DetectorErrorModel.from_circuit, lambda: self.to_sdim(self.ir))

    def frame_setup(self, batch, output):
        from sdim import Program
        return Case(lambda c: Program(c).sample_detectors(1, dtype="auto"), lambda: self.to_sdim(self.ir))

    def frame_sample(self, batch, output):
        packed = self._packed(output)
        program = self._program()
        return Case(lambda: program.sample_detectors(batch, dtype="auto", bit_packed=packed))

    def measure_sample(self, batch, output):
        packed = self._packed(output)
        program = self._program()
        return Case(lambda: program.sample_measurements(batch, dtype="auto", bit_packed=packed))

    def dem_setup(self, batch, output):
        seed = self.args.seed
        return Case(lambda dem: dem.compile_sampler(seed, dtype="auto").sample(1), self._fresh_dem)

    def dem_sample(self, batch, output):
        packed = self._packed(output)
        sampler = self._get("sampler", lambda: self._dem().compile_sampler(self.args.seed, dtype="auto"))
        return Case(lambda: sampler.sample(batch, bit_packed=packed))

    def _make_decoder(self, dem):
        from shepherd.decoder import Decoder
        return Decoder.create("pymatching").compile_decoder_for_dem(dem)

    def decoder_setup(self, batch, output):
        return Case(self._make_decoder, self._fresh_dem)

    def decode(self, batch, output):
        decoder = self._get("decoder", lambda: self._make_decoder(self._dem()))
        detectors, _ = self._dem().compile_sampler(self.args.seed + 1, dtype="auto").sample(batch)
        return Case(lambda: decoder.decode_shots(detectors))

    def _noiseless(self):
        """The circuit without noise and without the resets that act on |0>, which Stim also gets."""
        from circuits import build
        ir = self._get("clean", lambda: self.without_resets(build(self.spec.replace(noise="none"))))
        return self.to_sdim(ir)

    def one_shot(self, batch, output):
        from sdim import Program
        return Case(lambda c: Program(c).sample_measurements(1, method="tableau"), self._noiseless)

    def one_shot_again(self, batch, output):
        from sdim import Program
        program = Program(self._noiseless())
        return Case(lambda: program.sample_measurements(1, method="tableau"))
