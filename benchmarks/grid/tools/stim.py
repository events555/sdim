"""
Stim, at q = 2.

Its setup and error model calls reuse one input object: Stim keeps nothing on it, and building
the input again before every call would only leave it a colder cache.
"""

from __future__ import annotations

from api import Case, NotSupported

NAME = "stim"
PYTHON_ENV = ("GRID_PYTHON_STIM",)
REFERENCE = False


def versions(args) -> dict:
    import numpy
    import stim
    return {"stim": stim.__version__, "module": stim.Circuit.__module__, "numpy": numpy.__version__}


class Runner:
    def __init__(self, ir, spec, args):
        if ir.d != 2:
            raise NotSupported(f"Stim simulates qubits only; this circuit has q = {ir.d}")
        self.ir, self.spec, self.args = ir, spec, args

    def _text(self):
        from circuits import to_stim_text
        return to_stim_text(self.ir)

    def _circuit(self):
        import stim
        return stim.Circuit(self._text())

    def build(self, batch, output):
        import stim

        from circuits import to_stim_text
        return Case(lambda: stim.Circuit(to_stim_text(self.ir)))

    def read(self, batch, output):
        import stim

        from loops import loop_text
        text = loop_text(self.spec)
        return Case(lambda: stim.Circuit(text))

    def loop_dem(self, batch, output):
        import stim

        from loops import loop_text
        text = loop_text(self.spec)
        return Case(lambda: stim.Circuit(text).detector_error_model())

    def dem(self, batch, output):
        circuit = self._circuit()
        return Case(lambda: circuit.detector_error_model())

    def frame_setup(self, batch, output):
        circuit, seed = self._circuit(), self.args.seed
        return Case(lambda: circuit.compile_detector_sampler(seed=seed).sample(1, separate_observables=True,
                                                                               bit_packed=True))

    def frame_sample(self, batch, output):
        sampler = self._circuit().compile_detector_sampler(seed=self.args.seed)
        packed = output == "packed"
        return Case(lambda: sampler.sample(batch, separate_observables=True, bit_packed=packed))

    def measure_sample(self, batch, output):
        sampler = self._circuit().compile_sampler(seed=self.args.seed)
        packed = output == "packed"
        return Case(lambda: sampler.sample(batch, bit_packed=packed))

    def dem_setup(self, batch, output):
        dem, seed = self._circuit().detector_error_model(), self.args.seed
        return Case(lambda: dem.compile_sampler(seed=seed).sample(1, bit_packed=True))

    def dem_sample(self, batch, output):
        sampler = self._circuit().detector_error_model().compile_sampler(seed=self.args.seed)
        packed = output == "packed"
        return Case(lambda: sampler.sample(batch, bit_packed=packed))

    def _noiseless(self):
        import stim
        from adapters.sdim_adapter import _without_fresh_resets
        from circuits import build, to_stim_text
        return stim.Circuit(to_stim_text(_without_fresh_resets(build(self.spec.replace(noise="none")))))

    def one_shot(self, batch, output):
        import stim
        seed = self.args.seed

        def run(circuit):
            sim = stim.TableauSimulator(seed=seed)
            sim.do_circuit(circuit)
            return sim.current_measurement_record()

        return Case(run, self._noiseless)

    def one_shot_again(self, batch, output):
        circuit = self._noiseless()
        return Case(lambda: self.one_shot(batch, output).run(circuit))
