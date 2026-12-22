"""PyMatching, on the decomposed detector error model and samples that Stim makes, at q = 2."""

from __future__ import annotations

from api import Case, NotSupported

NAME = "pymatching"
PYTHON_ENV = ("GRID_PYTHON_PYMATCHING", "GRID_PYTHON_STIM")
REFERENCE = False


def versions(args) -> dict:
    import numpy
    import pymatching
    import stim
    return {"pymatching": pymatching.__version__, "stim": stim.__version__, "numpy": numpy.__version__}


class Runner:
    def __init__(self, ir, spec, args):
        if ir.d != 2:
            raise NotSupported(f"PyMatching decodes qubits only; this circuit has q = {ir.d}")
        self.ir, self.args = ir, args
        self._circuit_cache = self._dem_cache = None

    def _circuit(self):
        import stim

        from circuits import to_stim_text
        if self._circuit_cache is None:
            self._circuit_cache = stim.Circuit(to_stim_text(self.ir))
        return self._circuit_cache

    def _dem(self):
        if self._dem_cache is None:
            self._dem_cache = self._circuit().detector_error_model(decompose_errors=True)
        return self._dem_cache

    def decoder_setup(self, batch, output):
        import pymatching
        dem = self._dem()
        return Case(lambda: pymatching.Matching.from_detector_error_model(dem))

    def decode(self, batch, output):
        import pymatching
        matching = pymatching.Matching.from_detector_error_model(self._dem())
        sampler = self._circuit().detector_error_model().compile_sampler(seed=self.args.seed + 1)
        detectors = sampler.sample(batch, bit_packed=True)[0]
        return Case(lambda: matching.decode_batch(detectors, bit_packed_shots=True, bit_packed_predictions=True))
